import copy
import hashlib
import hmac
import json
import secrets
import struct
import time
from multiprocessing import shared_memory
from pathlib import Path

import numpy as np
import torch
import ray
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric import mldsa, mlkem
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from flwr.serverapp import ServerApp
from flwr.serverapp.strategy import FedAvg
from flwr.simulation import run_simulation
from sklearn.metrics import average_precision_score, roc_auc_score

from .settings import DEVICE, N_CLIENTS, PARTITION_SEED, COMMITTEE_SIZE, SKETCH_DIM, SKETCH_SCALE, FIXED_POINT_SCALE, MAX_UPDATE_MAGNITUDE, SOURCE_CLASS
from .model import build_mlp, train_local, focal_loss, ulb_loss, predict_scores, select_threshold, set_seed, set_ulb_weight
from .evaluation import calculate_metrics
from .attacks import MALICIOUS_CLIENTS, BACKDOORS, attack_plan, apply_attack, trigger_inputs
from .crypto import *
from .secure_aggregation import *
from .sketch import sketch_update, quantise_sketch
from .committee import CommitteeNode, committee_distances
from .defence import select_updates, selection_metrics
from .data import load_ieee, load_ulb, client_partition
from .results import load_result, result_path, save_results, write_config

shared_blocks = {}
client_rows = {}


def share_array(values):
    block = shared_memory.SharedMemory(create=True, size=values.nbytes)
    np.ndarray(values.shape, dtype=values.dtype, buffer=block.buf)[:] = values
    return block, [block.name, list(values.shape), values.dtype.str]

def load_client_data(state, client):
    descriptors = json.loads(state["bootstrap"])["shared"]
    blocks = {name: shared_memory.SharedMemory(name=descriptor[0]) for name, descriptor in descriptors.items()}
    arrays = {name: np.ndarray(tuple(descriptor[1]), dtype=np.dtype(descriptor[2]), buffer=blocks[name].buf) for name, descriptor in descriptors.items()}
    rows = np.flatnonzero(arrays["assignment"] == client)
    X, y = arrays["X"][rows], arrays["y"][rows]
    for block in blocks.values(): block.close()
    return X, y, rows

def client_reply(message, fields):
    return Message(RecordDict({"config": ConfigRecord(fields)}), reply_to=message)

def client_register(message, context, client, trusted_server_sign_public):
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric import mldsa, mlkem
    config = message.content["config"]
    if config["server-sign-public"] != trusted_server_sign_public:
        raise InvalidSignature("Untrusted server signing key.")
    server_sign = mldsa.MLDSA65PublicKey.from_public_bytes(trusted_server_sign_public)
    server_sign.verify(config["server-challenge-signature"], server_registration_message(config["session"], config["server-kem-public"]))
    kem_seed, sign_seed = secrets.token_bytes(64), secrets.token_bytes(32)
    kem_private, sign_private = mlkem.MLKEM768PrivateKey.from_seed_bytes(kem_seed), mldsa.MLDSA65PrivateKey.from_seed_bytes(sign_seed)
    kem_public, sign_public = kem_private.public_key().public_bytes_raw(), sign_private.public_key().public_bytes_raw()
    registration = client_registration_message(config["session"], client, kem_public, sign_public)
    context.state["c6"] = ConfigRecord({"session": config["session"], "client-id": client, "server-sign-public": trusted_server_sign_public, "kem-seed": kem_seed, "sign-seed": sign_seed, "bootstrap": config["bootstrap"]})
    return client_reply(message, {"client-id": client, "kem-public": kem_public, "sign-public": sign_public, "registration-signature": sign_private.sign(registration)})

def client_encapsulate(message, context, client, trusted_server_sign_public):
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric import mldsa, mlkem
    config, state = message.content["config"], context.state["c6"]
    session = config["session"]
    if session != state["session"] or config["server-sign-public"] != trusted_server_sign_public:
        raise ValueError("Setup identity or session mismatch.")
    kem_keys, sign_keys = config["kem-public-keys"], config["sign-public-keys"]
    roster = roster_message(session, kem_keys, sign_keys)
    mldsa.MLDSA65PublicKey.from_public_bytes(trusted_server_sign_public).verify(config["roster-signature"], roster)
    client_sign = mldsa.MLDSA65PrivateKey.from_seed_bytes(state["sign-seed"])
    client_kem = mlkem.MLKEM768PrivateKey.from_seed_bytes(state["kem-seed"])
    if client_sign.public_key().public_bytes_raw() != sign_keys[client] or client_kem.public_key().public_bytes_raw() != kem_keys[client]:
        raise InvalidSignature("Client key roster mismatch.")
    state["kem-public-keys"], state["sign-public-keys"] = kem_keys, sign_keys
    server_secret, server_ciphertext = mlkem.MLKEM768PublicKey.from_public_bytes(config["server-kem-public"]).encapsulate()
    state["client-to-server-key"] = derive_key(server_secret, session, f"C6 client-to-server|{client}".encode())
    state["server-to-client-key"] = derive_key(server_secret, session, f"C6 server-to-client|{client}".encode())
    recipients, ciphertexts, signatures, confirmations = [], [], [], []
    for recipient in range(client + 1, N_CLIENTS):
        shared_secret, ciphertext = mlkem.MLKEM768PublicKey.from_public_bytes(kem_keys[recipient]).encapsulate()
        pair_key = derive_key(shared_secret, session, f"C6 pair mask|{client}|{recipient}".encode())
        state[f"pair-{recipient}"] = pair_key
        recipients.append(recipient)
        ciphertexts.append(ciphertext)
        signatures.append(client_sign.sign(pair_kem_message(session, client, recipient, ciphertext)))
        confirmations.append(hmac.digest(pair_key, pair_confirmation_message(session, client, recipient), "sha256"))
    confirmation = hmac.digest(server_secret, server_confirmation_message(session, client), "sha256")
    return client_reply(message, {"client-id": client, "server-ciphertext": server_ciphertext, "server-signature": client_sign.sign(client_server_kem_message(session, client, server_ciphertext)), "server-confirmation": confirmation, "pair-recipients": recipients, "pair-ciphertexts": ciphertexts, "pair-signatures": signatures, "pair-confirmations": confirmations})

def client_decapsulate(message, context, client):
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric import mldsa, mlkem
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    config, state = message.content["config"], context.state["c6"]
    if config["session"] != state["session"] or config["sign-public-keys"] != state["sign-public-keys"]:
        raise ValueError("Setup session or roster mismatch.")
    kem_private, sign_keys = mlkem.MLKEM768PrivateKey.from_seed_bytes(state["kem-seed"]), state["sign-public-keys"]
    all_senders, all_recipients = config["pair-senders"], config["pair-recipients"]
    all_ciphertexts, all_signatures, all_confirmations = config["pair-ciphertexts"], config["pair-signatures"], config["pair-confirmations"]
    pairs = list(zip(all_senders, all_recipients))
    expected_pairs = [(low, high) for low in range(N_CLIENTS) for high in range(low + 1, N_CLIENTS)]
    if pairs != expected_pairs or not (len(pairs) == len(all_ciphertexts) == len(all_signatures) == len(all_confirmations)):
        raise ValueError("Signed pairwise KEM roster is incomplete or out of order.")
    relay = pair_relay_message(state["session"], all_senders, all_recipients, all_ciphertexts, all_signatures, all_confirmations)
    mldsa.MLDSA65PublicKey.from_public_bytes(state["server-sign-public"]).verify(config["relay-signature"], relay)
    incoming = [(sender, ciphertext, signature, confirmation) for sender, recipient, ciphertext, signature, confirmation in zip(all_senders, all_recipients, all_ciphertexts, all_signatures, all_confirmations) if int(recipient) == client]
    if [int(row[0]) for row in incoming] != list(range(client)):
        raise ValueError(f"Client {client} received an incomplete pairwise KEM roster.")
    for sender, ciphertext, signature, confirmation in incoming:
        sender = int(sender)
        if sender >= client:
            raise ValueError("Pairwise KEM sender has invalid ordering.")
        signer = mldsa.MLDSA65PublicKey.from_public_bytes(sign_keys[sender])
        signer.verify(signature, pair_kem_message(state["session"], sender, client, ciphertext))
        secret = kem_private.decapsulate(ciphertext)
        pair_key = derive_key(secret, state["session"], f"C6 pair mask|{sender}|{client}".encode())
        expected = hmac.digest(pair_key, pair_confirmation_message(state["session"], sender, client), "sha256")
        if not hmac.compare_digest(expected, confirmation):
            raise InvalidSignature("Pairwise KEM confirmation failed.")
        state[f"pair-{sender}"] = pair_key
    group_ids, group_nonces = config["group-recipient-ids"], config["group-key-nonces"]
    group_ciphertexts, group_signatures = config["group-key-ciphertexts"], config["group-key-signatures"]
    if list(group_ids) != list(range(N_CLIENTS)) or not (len(group_ids) == len(group_nonces) == len(group_ciphertexts) == len(group_signatures)):
        raise ValueError("C6 broadcast-key wrappers are incomplete.")
    index = int(group_ids.index(client))
    group_aad = make_aad(state["session"], config["dataset"], config["condition"], config["partition"], int(config["seed"]), 0, client, "group-key-wrap")
    mldsa.MLDSA65PublicKey.from_public_bytes(state["server-sign-public"]).verify(group_signatures[index], group_aad + group_nonces[index] + group_ciphertexts[index])
    state["broadcast-key"] = AESGCM(state["server-to-client-key"]).decrypt(group_nonces[index], group_ciphertexts[index], group_aad)
    pair_count = sum(f"pair-{peer}" in state for peer in range(N_CLIENTS) if peer != client)
    if pair_count != N_CLIENTS - 1:
        raise RuntimeError("Pairwise setup is incomplete.")
    return client_reply(message, {"client-id": client, "pair-count": pair_count})

def committee_roster_message(session, kem_public, sign_public):
    return b"C6 committee roster|" + session.encode() + b"".join(kem_public) + b"".join(sign_public)

def client_share(message, context, client, trusted_server_sign_public):
    import aqfl_committee as rust
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric import mldsa
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    config, state = message.content["config"], context.state["c6"]
    dataset, partition, seed, round_number = config["dataset"], config["partition"], int(config["seed"]), int(config["training-round"])
    if config["session"] != state["session"] or config["server-sign-public"] != trusted_server_sign_public: raise InvalidSignature("C6 session or server identity mismatch.")
    roster = committee_roster_message(state["session"], config["committee-kem-public"], config["committee-sign-public"])
    mldsa.MLDSA65PublicKey.from_public_bytes(trusted_server_sign_public).verify(config["committee-roster-signature"], roster)
    aad = make_aad(state["session"], dataset, config["condition"], partition, seed, round_number, -1, "server-to-client-broadcast")
    if config["global-aad"] != aad: raise InvalidSignature("Global-model metadata mismatch.")
    started = time.perf_counter()
    mldsa.MLDSA65PublicKey.from_public_bytes(trusted_server_sign_public).verify(config["global-signature"], aad + config["global-nonce"] + config["global-ciphertext"])
    global_vector = np.frombuffer(AESGCM(state["broadcast-key"]).decrypt(config["global-nonce"], config["global-ciphertext"], aad), dtype="<f4").copy()
    receive_ms = (time.perf_counter() - started) * 1000
    model = build_mlp(29 if dataset == "European ULB" else 452)
    model.load_state_dict(vector_to_state(model.state_dict(), global_vector))
    bootstrap = json.loads(state["bootstrap"])
    set_ulb_weight(bootstrap["ulb_positive_weight"])
    X, y, rows = load_client_data(state, client)
    X, y = apply_attack(X, y, rows, config["condition"], client, bootstrap["attack"])
    client_seed = 1_000_000 * (seed + 1) + 1_000 * client + round_number
    train_local(model, torch.from_numpy(X).to(DEVICE), torch.from_numpy(y).reshape(-1, 1).to(DEVICE), client_seed, focal_loss if dataset == "IEEE-CIS" else ulb_loss)
    if config["condition"] == "C2-SF" and client in MALICIOUS_CLIENTS:
        global_state = vector_to_state(model.state_dict(), global_vector)
        model.load_state_dict({name: 2 * global_state[name].to(value.device) - value for name, value in model.state_dict().items()})
    delta = state_to_vector(model.state_dict()).astype(np.float64) - global_vector.astype(np.float64)
    state["pending-update"], state["pending-count"], state["pending-round"] = delta.astype("<f8").tobytes(), len(rows), round_number
    started = time.perf_counter()
    sketch = sketch_update(delta)
    projection_ms = (time.perf_counter() - started) * 1000
    started = time.perf_counter()
    shares = rust.share(quantise_sketch(sketch).tolist())
    signer = mldsa.MLDSA65PrivateKey.from_seed_bytes(state["sign-seed"])
    sealed = [seal_for_recipient(shares[member], config["committee-kem-public"][member], signer, state["session"], round_number, client, member, "client-sketch-share") for member in range(COMMITTEE_SIZE)]
    sharing_ms = (time.perf_counter() - started) * 1000
    fields = {"client-id": client, "round": round_number, "sample-count": len(rows), "capsules": [row["capsule"] for row in sealed], "aads": [row["aad"] for row in sealed], "nonces": [row["nonce"] for row in sealed], "ciphertexts": [row["ciphertext"] for row in sealed], "signatures": [row["signature"] for row in sealed], "receive-ms": receive_ms, "projection-ms": projection_ms, "sharing-ms": sharing_ms}
    return client_reply(message, fields)

def client_aggregate(message, context, client):
    from cryptography.hazmat.primitives.asymmetric import mldsa
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    config, state = message.content["config"], context.state["c6"]
    round_number, selected = int(config["training-round"]), list(config["selected-clients"])
    if state["pending-round"] != round_number or config["session"] != state["session"] or len(selected) < 2: raise ValueError("Invalid C6 aggregation phase.")
    statement = json.dumps([state["session"], round_number, selected], separators=(",", ":")).encode()
    mldsa.MLDSA65PublicKey.from_public_bytes(state["server-sign-public"]).verify(config["selection-signature"], statement)
    signer = mldsa.MLDSA65PrivateKey.from_seed_bytes(state["sign-seed"])
    if client not in selected:
        del state["pending-update"]
        return client_reply(message, {"client-id": client, "round": round_number, "selected": False, "signature": signer.sign(statement + client.to_bytes(2, "big"))})
    started = time.perf_counter()
    update = np.frombuffer(state["pending-update"], dtype="<f8")
    encoded = encode_update(update, int(state["pending-count"]))
    pair_secrets = {peer: state[f"pair-{peer}"] for peer in selected if peer != client}
    masked = selected_mask(encoded, client, selected, pair_secrets, state["session"], round_number)
    aad = make_aad(state["session"], config["dataset"], config["condition"], config["partition"], int(config["seed"]), round_number, client, "client-to-server-selected")
    nonce = round_nonce(state["session"], round_number)
    ciphertext = AESGCM(state["client-to-server-key"]).encrypt(nonce, struct.pack("<Q", int(state["pending-count"])) + masked.tobytes(), aad)
    signature = signer.sign(aad + nonce + ciphertext)
    del state["pending-update"]
    return client_reply(message, {"client-id": client, "round": round_number, "selected": True, "aad": aad, "nonce": nonce, "ciphertext": ciphertext, "signature": signature, "send-ms": (time.perf_counter() - started) * 1000})

def make_client_app(trusted_server_sign_public):
    client_app = ClientApp()
    @client_app.train()
    def train(message, context):
        phase = message.content["config"]["phase"]
        client = int(context.node_config["partition-id"]) if phase == "register" else int(context.state["c6"]["client-id"])
        if phase == "register": return client_register(message, context, client, trusted_server_sign_public)
        if phase == "encapsulate": return client_encapsulate(message, context, client, trusted_server_sign_public)
        if phase == "decapsulate": return client_decapsulate(message, context, client)
        if phase == "sketch": return client_share(message, context, client, trusted_server_sign_public)
        if phase == "aggregate": return client_aggregate(message, context, client)
        raise ValueError(f"Unknown C6 phase: {phase}")
    return client_app

def replace_message(message, fields):
    message.content["arrays"] = ArrayRecord()
    message.content["config"] = ConfigRecord(fields)
    return message

def register_client_roster(strategy, replies):
    client_ids = []
    for reply in replies:
        fields, client = reply.content["config"], int(reply.content["config"]["client-id"])
        if client < 0 or client >= N_CLIENTS or client in client_ids:
            raise ValueError("Invalid or duplicate C6 client identity.")
        signer = mldsa.MLDSA65PublicKey.from_public_bytes(fields["sign-public"])
        signer.verify(fields["registration-signature"], client_registration_message(strategy.session, client, fields["kem-public"], fields["sign-public"]))
        client_ids.append(client)
        strategy.kem_public_keys[client], strategy.sign_public_keys[client] = fields["kem-public"], fields["sign-public"]
    check_client_ids(client_ids)
    if any(key is None for key in strategy.kem_public_keys + strategy.sign_public_keys):
        raise RuntimeError("C6 trusted client-key roster is incomplete.")
    strategy.setup_client_bytes += sum(application_bytes(dict(reply.content["config"])) for reply in replies)

def establish_transport_and_relay_pairs(strategy, replies):
    strategy.transport_keys, strategy.pair_capsules = {}, []
    for reply in replies:
        fields, client = reply.content["config"], int(reply.content["config"]["client-id"])
        signer = mldsa.MLDSA65PublicKey.from_public_bytes(strategy.sign_public_keys[client])
        signer.verify(fields["server-signature"], client_server_kem_message(strategy.session, client, fields["server-ciphertext"]))
        server_secret = strategy.server_kem_private.decapsulate(fields["server-ciphertext"])
        expected = hmac.digest(server_secret, server_confirmation_message(strategy.session, client), "sha256")
        if not hmac.compare_digest(expected, fields["server-confirmation"]):
            raise InvalidSignature("Client-server KEM confirmation failed.")
        strategy.transport_keys[client] = {"client-to-server": derive_key(server_secret, strategy.session, f"C6 client-to-server|{client}".encode()), "server-to-client": derive_key(server_secret, strategy.session, f"C6 server-to-client|{client}".encode())}
        recipients, ciphertexts, signatures, confirmations = fields["pair-recipients"], fields["pair-ciphertexts"], fields["pair-signatures"], fields["pair-confirmations"]
        if recipients != list(range(client + 1, N_CLIENTS)) or not (len(ciphertexts) == len(signatures) == len(confirmations) == len(recipients)):
            raise ValueError("C6 pairwise KEM message set is incomplete.")
        for recipient, ciphertext, signature, confirmation in zip(recipients, ciphertexts, signatures, confirmations):
            signer.verify(signature, pair_kem_message(strategy.session, client, recipient, ciphertext))
            strategy.pair_capsules.append({"sender": client, "recipient": recipient, "ciphertext": ciphertext, "signature": signature, "confirmation": confirmation})
    pair_ids = {(row["sender"], row["recipient"]) for row in strategy.pair_capsules}
    expected_pairs = {(low, high) for low in range(N_CLIENTS) for high in range(low + 1, N_CLIENTS)}
    if pair_ids != expected_pairs:
        raise RuntimeError(f"C6 pair coverage mismatch: {sorted(pair_ids)}")
    strategy.setup_client_bytes += sum(application_bytes(dict(reply.content["config"])) for reply in replies)

def verify_pairwise_setup(strategy, replies):
    client_ids = [int(reply.content["config"]["client-id"]) for reply in replies]
    if any(int(reply.content["config"]["pair-count"]) != N_CLIENTS - 1 for reply in replies):
        raise RuntimeError("C6 pairwise setup is incomplete.")
    check_client_ids(client_ids)
    strategy.setup_client_bytes += sum(application_bytes(dict(reply.content["config"])) for reply in replies)
    strategy.key_establishment_ms = (time.perf_counter() - strategy.setup_started) * 1000

def plaintext_fedavg_bytes(run_config, parameter_count, round_number):
    assignment = f"{run_config['dataset']}_{run_config['partition']}_seed{PARTITION_SEED}"
    down = application_bytes({"dataset": run_config["dataset"], "assignment": assignment, "seed": run_config["seed"], "server-round": round_number})
    up = sum(application_bytes({"num-examples": len(rows), "client-id": client}) for client, rows in enumerate(client_rows[assignment]))
    return 2 * N_CLIENTS * parameter_count * 4 + N_CLIENTS * down + up

def configure_setup(strategy, server_round, messages, config, arrays):
    strategy.current_arrays = arrays
    messages, values = list(messages), dict(config)
    if server_round == 1:
        strategy.setup_started = time.perf_counter()
        server_kem_public = strategy.server_kem_private.public_key().public_bytes_raw()
        challenge = strategy.server_signing_key.sign(server_registration_message(strategy.session, server_kem_public))
        for message in messages:
            fields = {**values, "phase": "register", "session": strategy.session, "server-kem-public": server_kem_public, "server-sign-public": strategy.server_signing_public, "server-challenge-signature": challenge, "bootstrap": strategy.bootstrap}
            strategy.setup_server_bytes += application_bytes(fields)
            replace_message(message, fields)
        return messages
    if server_round == 2:
        roster = roster_message(strategy.session, strategy.kem_public_keys, strategy.sign_public_keys)
        roster_signature = strategy.server_signing_key.sign(roster)
        for message in messages:
            fields = {**values, "phase": "encapsulate", "session": strategy.session, "server-kem-public": strategy.server_kem_private.public_key().public_bytes_raw(), "server-sign-public": strategy.server_signing_public, "kem-public-keys": strategy.kem_public_keys, "sign-public-keys": strategy.sign_public_keys, "roster-signature": roster_signature}
            strategy.setup_server_bytes += application_bytes(fields)
            replace_message(message, fields)
        return messages
    if server_round == 3:
        capsules = sorted(strategy.pair_capsules, key=lambda row: (row["sender"], row["recipient"]))
        senders, recipients = [row["sender"] for row in capsules], [row["recipient"] for row in capsules]
        ciphertexts, signatures, confirmations = [row["ciphertext"] for row in capsules], [row["signature"] for row in capsules], [row["confirmation"] for row in capsules]
        relay = pair_relay_message(strategy.session, senders, recipients, ciphertexts, signatures, confirmations)
        strategy.broadcast_key = secrets.token_bytes(32)
        group_ids, group_nonces, group_ciphertexts, group_signatures = [], [], [], []
        for client in range(N_CLIENTS):
            group_aad = make_aad(strategy.session, values["dataset"], values["condition"], values["partition"], values["seed"], 0, client, "group-key-wrap")
            nonce = hashlib.sha256(strategy.session.encode() + b"group-key" + client.to_bytes(2, "big")).digest()[:12]
            ciphertext = AESGCM(strategy.transport_keys[client]["server-to-client"]).encrypt(nonce, strategy.broadcast_key, group_aad)
            group_ids.append(client)
            group_nonces.append(nonce)
            group_ciphertexts.append(ciphertext)
            group_signatures.append(strategy.server_signing_key.sign(group_aad + nonce + ciphertext))
        fields = {**values, "phase": "decapsulate", "session": strategy.session, "sign-public-keys": strategy.sign_public_keys, "pair-senders": senders, "pair-recipients": recipients, "pair-ciphertexts": ciphertexts, "pair-signatures": signatures, "pair-confirmations": confirmations, "relay-signature": strategy.server_signing_key.sign(relay), "group-recipient-ids": group_ids, "group-key-nonces": group_nonces, "group-key-ciphertexts": group_ciphertexts, "group-key-signatures": group_signatures}
        for message in messages:
            strategy.setup_server_bytes += application_bytes(fields)
            replace_message(message, fields)
        strategy.transport_keys = {client: {"client-to-server": keys["client-to-server"]} for client, keys in strategy.transport_keys.items()}
        return messages

def configure_c6_train(strategy, server_round, arrays, config, grid):
    if server_round >= 4 and server_round % 2 == 0: strategy.round_started = time.perf_counter()
    preparation_started = time.perf_counter()
    messages = FedAvg.configure_train(strategy, server_round, arrays, config, grid)
    strategy.current_arrays = arrays
    if server_round <= 3: return configure_setup(strategy, server_round, messages, config, arrays)
    values = dict(config)
    strategy.training_round = (server_round - 4) // 2 + 1
    if server_round % 2 == 0:
        strategy.round_server_bytes = 0
        global_bytes = state_to_vector(arrays.to_torch_state_dict()).astype("<f4", copy=False).tobytes()
        aad = make_aad(strategy.session, values["dataset"], values["condition"], values["partition"], values["seed"], strategy.training_round, -1, "server-to-client-broadcast")
        nonce = round_nonce(strategy.session, strategy.training_round)
        ciphertext = AESGCM(strategy.broadcast_key).encrypt(nonce, global_bytes, aad)
        signature = strategy.server_signing_key.sign(aad + nonce + ciphertext)
        kem_keys = [keys[0] for keys in strategy.committee_keys]
        sign_keys = [keys[1] for keys in strategy.committee_keys]
        roster_signature = strategy.server_signing_key.sign(committee_roster_message(strategy.session, kem_keys, sign_keys))
        for message in messages:
            fields = {**values, "phase": "sketch", "session": strategy.session, "training-round": strategy.training_round, "server-sign-public": strategy.server_signing_public, "global-aad": aad, "global-nonce": nonce, "global-ciphertext": ciphertext, "global-signature": signature, "committee-kem-public": kem_keys, "committee-sign-public": sign_keys, "committee-roster-signature": roster_signature}
            strategy.round_server_bytes += application_bytes(fields)
            replace_message(message, fields)
    else:
        statement = json.dumps([strategy.session, strategy.training_round, strategy.selected], separators=(",", ":")).encode()
        signature = strategy.server_signing_key.sign(statement)
        for message in messages:
            fields = {**values, "phase": "aggregate", "session": strategy.session, "training-round": strategy.training_round, "selected-clients": strategy.selected, "selection-signature": signature}
            strategy.round_server_bytes += application_bytes(fields)
            replace_message(message, fields)
    if server_round % 2 == 0: strategy.round_server_prepare_ms = (time.perf_counter() - preparation_started) * 1000
    else: strategy.last_round_metrics["server_crypto_prepare_ms"] += (time.perf_counter() - preparation_started) * 1000
    return messages

def process_sketch_replies(strategy, replies):
    fields = [dict(reply.content["config"]) for reply in replies]
    clients = [int(row["client-id"]) for row in fields]
    check_client_ids(clients)
    ordered = [fields[clients.index(client)] for client in range(N_CLIENTS)]
    if any(int(row["round"]) != strategy.training_round for row in ordered): raise RuntimeError("Sketch reply has the wrong round.")
    counts = [int(row["sample-count"]) for row in ordered]
    if sum(counts) != strategy.training_examples: raise RuntimeError("Client sample counts differ from training data.")
    messages = [[{"capsule": row["capsules"][member], "aad": row["aads"][member], "nonce": row["nonces"][member], "ciphertext": row["ciphertexts"][member], "signature": row["signatures"][member]} for member in range(COMMITTEE_SIZE)] for row in ordered]
    distances, compute_ms, reduction_ms, forwarded_bytes, peer_bytes, matrix_bytes = committee_distances(strategy.committee_nodes, strategy.committee_keys, messages, strategy.sign_public_keys, strategy.server_kem_private, strategy.session, strategy.training_round)
    if not np.isfinite(distances).all() or not np.allclose(distances, distances.T) or not np.all(np.diag(distances) == 0): raise RuntimeError("Invalid committee distance matrix.")
    started = time.perf_counter()
    strategy.selected = select_updates(distances)
    spectral_ms = (time.perf_counter() - started) * 1000
    if len(strategy.selected) < 2: raise RuntimeError("Fewer than two clients selected.")
    strategy.selected_counts = {client: counts[client] for client in strategy.selected}
    strategy.selection_history.append({"round": strategy.training_round, **selection_metrics(strategy.selected, counts, strategy.run_config["condition"])})
    strategy.round_client_bytes = sum(application_bytes(row) for row in ordered)
    strategy.round_forwarded_bytes = forwarded_bytes
    strategy.round_peer_bytes = peer_bytes
    strategy.round_matrix_bytes = matrix_bytes
    strategy.last_round_metrics = {"projection_ms": max(float(row["projection-ms"]) for row in ordered), "sharing_ms": max(float(row["sharing-ms"]) for row in ordered), "committee_distance_ms": compute_ms, "resharing_reconstruction_ms": reduction_ms, "spectral_ms": spectral_ms, "receive_ms": max(float(row["receive-ms"]) for row in ordered), "server_crypto_prepare_ms": strategy.round_server_prepare_ms}
    return strategy.current_arrays

def process_aggregate_replies(strategy, replies):
    started = time.perf_counter()
    fields = [dict(reply.content["config"]) for reply in replies]
    clients = [int(row["client-id"]) for row in fields]
    check_client_ids(clients)
    selected_set = set(strategy.selected)
    statement = json.dumps([strategy.session, strategy.training_round, strategy.selected], separators=(",", ":")).encode()
    masked_sum = np.zeros(strategy.parameter_count, dtype="<u8")
    sample_total, send_ms = 0, 0.0
    for client, row in zip(clients, fields):
        if int(row["round"]) != strategy.training_round or bool(row["selected"]) != (client in selected_set): raise RuntimeError("Selected-client response mismatch.")
        signer = mldsa.MLDSA65PublicKey.from_public_bytes(strategy.sign_public_keys[client])
        if client not in selected_set:
            signer.verify(row["signature"], statement + client.to_bytes(2, "big"))
            continue
        aad = make_aad(strategy.session, strategy.run_config["dataset"], strategy.run_config["condition"], strategy.run_config["partition"], strategy.run_config["seed"], strategy.training_round, client, "client-to-server-selected")
        if row["aad"] != aad or row["nonce"] != round_nonce(strategy.session, strategy.training_round): raise InvalidSignature("Selected update metadata mismatch.")
        signer.verify(row["signature"], aad + row["nonce"] + row["ciphertext"])
        plaintext = AESGCM(strategy.transport_keys[client]["client-to-server"]).decrypt(row["nonce"], row["ciphertext"], aad)
        count = struct.unpack("<Q", plaintext[:8])[0]
        if count != strategy.selected_counts[client] or len(plaintext) != 8 + 8 * strategy.parameter_count: raise ValueError("Selected update count or size mismatch.")
        np.add(masked_sum, np.frombuffer(plaintext[8:], dtype="<u8"), out=masked_sum)
        sample_total += count
        send_ms = max(send_ms, float(row["send-ms"]))
    if sample_total != sum(strategy.selected_counts.values()): raise RuntimeError("Missing selected update.")
    if FIXED_POINT_SCALE * sample_total * MAX_UPDATE_MAGNITUDE >= 2**63: raise OverflowError("Aggregate bound exceeds signed range.")
    current = strategy.current_arrays.to_torch_state_dict()
    updated = state_to_vector(current).astype(np.float64) + decode_aggregate(masked_sum, sample_total)
    strategy.current_arrays = ArrayRecord(vector_to_state(current, updated))
    aggregation_ms = (time.perf_counter() - started) * 1000
    bytes_up = strategy.round_client_bytes + sum(application_bytes(row) for row in fields)
    bytes_total = strategy.round_server_bytes + bytes_up + strategy.round_forwarded_bytes + strategy.round_peer_bytes + strategy.round_matrix_bytes
    reference = plaintext_fedavg_bytes(strategy.run_config, strategy.parameter_count, strategy.training_round)
    assert bytes_total == sum([bytes_up, strategy.round_server_bytes, strategy.round_forwarded_bytes, strategy.round_peer_bytes, strategy.round_matrix_bytes])
    strategy.last_round_metrics.update({"secure_aggregation_ms": aggregation_ms + send_ms, "total_security_ms": sum(strategy.last_round_metrics.values()) + aggregation_ms + send_ms, "client_to_server_bytes": bytes_up, "server_to_client_bytes": strategy.round_server_bytes, "server_to_committee_bytes": strategy.round_forwarded_bytes, "committee_to_committee_bytes": strategy.round_peer_bytes, "committee_to_server_bytes": strategy.round_matrix_bytes, "total_protocol_bytes": bytes_total, "plaintext_reference_bytes": reference, "communication_expansion": bytes_total / reference})
    return strategy.current_arrays

def aggregate_c6_train(strategy, server_round, replies):
    replies = list(replies)
    errors = [reply.error.reason for reply in replies if reply.has_error()]
    if errors or len(replies) != N_CLIENTS: raise RuntimeError(f"C6 round aborted: {errors}")
    if server_round == 1: register_client_roster(strategy, replies)
    elif server_round == 2: establish_transport_and_relay_pairs(strategy, replies)
    elif server_round == 3: verify_pairwise_setup(strategy, replies)
    elif server_round % 2 == 0: process_sketch_replies(strategy, replies)
    else: process_aggregate_replies(strategy, replies)
    return strategy.current_arrays, MetricRecord({})

class AQFLStrategy(FedAvg):
    def configure_train(self, server_round, arrays, config, grid):
        return configure_c6_train(self, server_round, arrays, config, grid)

    def aggregate_train(self, server_round, replies):
        return aggregate_c6_train(self, server_round, replies)


def run_one(grid, config, inputs, labels, plan, bootstrap, signer):
    dataset, condition, partition, seed = (config[name] for name in ["dataset", "condition", "partition", "seed"])
    set_seed(seed)
    model = build_mlp(inputs["training"].shape[1])
    setup_started = time.perf_counter()
    strategy = AQFLStrategy(fraction_train=1.0, fraction_evaluate=0.0, min_train_nodes=N_CLIENTS, min_available_nodes=N_CLIENTS)
    strategy.session = f"{condition}|{secrets.token_hex(16)}"
    strategy.run_config = {name: config[name] for name in ["dataset", "condition", "partition", "seed"]}
    strategy.bootstrap = bootstrap
    strategy.server_signing_key, strategy.server_signing_public = signer, signer.public_key().public_bytes_raw()
    strategy.server_kem_private = mlkem.MLKEM768PrivateKey.generate()
    strategy.committee_nodes = [CommitteeNode.remote(member, strategy.session) for member in range(COMMITTEE_SIZE)]
    try:
        strategy.committee_keys = ray.get([node.public_keys.remote() for node in strategy.committee_nodes])
        strategy.setup_committee_bytes = sum(application_bytes({"kem-public": kem, "sign-public": sign}) for kem, sign in strategy.committee_keys) + COMMITTEE_SIZE * application_bytes({"session": strategy.session})
        committee_setup_ms = (time.perf_counter() - setup_started) * 1000
        strategy.kem_public_keys, strategy.sign_public_keys = [None] * N_CLIENTS, [None] * N_CLIENTS
        strategy.transport_keys, strategy.pair_capsules = {}, []
        strategy.setup_server_bytes, strategy.setup_client_bytes = 0, 0
        strategy.parameter_count = sum(parameter.numel() for parameter in model.parameters())
        strategy.training_examples = len(labels["training"])
        strategy.selection_history, strategy.current_arrays = [], ArrayRecord(model.state_dict())
        history, best_state = [], [None]

        def evaluate_global(server_round, arrays):
            if server_round < 5 or server_round % 2 == 0: return
            model.load_state_dict(arrays.to_torch_state_dict())
            scores = predict_scores(model, inputs["validation"])
            row = {"round": (server_round - 3) // 2, "validation_ap": average_precision_score(labels["validation"], scores), "validation_auc_roc": roc_auc_score(labels["validation"], scores), "round_duration_seconds": time.perf_counter() - strategy.round_started, **strategy.last_round_metrics}
            history.append(row)
            if row["validation_ap"] > max((item["validation_ap"] for item in history[:-1]), default=-1): best_state[0] = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}

        values = ConfigRecord({"dataset": dataset, "assignment": f"{dataset}_{partition}_seed{PARTITION_SEED}", "partition": partition, "seed": seed, "condition": condition})
        strategy.start(grid=grid, initial_arrays=ArrayRecord(model.state_dict()), num_rounds=3 + 2 * config["rounds"], train_config=values, evaluate_fn=evaluate_global)
        if len(history) != config["rounds"] or best_state[0] is None: raise RuntimeError("The run did not complete every training round.")
        model.load_state_dict(best_state[0])
        validation_scores = predict_scores(model, inputs["validation"])
        threshold = select_threshold(labels["validation"], validation_scores)
        test_scores = predict_scores(model, inputs["test"])
        seed_row = {"dataset": dataset, "condition": condition, "partition": partition, "seed": seed, "device": str(DEVICE), "malicious_participation": 0.0 if condition == "C1" else 0.20, "best_round": max(history, key=lambda item: item["validation_ap"])["round"], "validation_threshold": threshold, "key_establishment_ms": strategy.key_establishment_ms + committee_setup_ms, "setup_communication_bytes": strategy.setup_server_bytes + strategy.setup_client_bytes + strategy.setup_committee_bytes}
        seed_row.update({f"validation_{name}": value for name, value in calculate_metrics(labels["validation"], validation_scores, threshold).items()})
        seed_row.update({f"test_{name}": value for name, value in calculate_metrics(labels["test"], test_scores, threshold).items()})
        rounds = [{**row, "dataset": dataset, "condition": condition, "partition": partition, "seed": seed} for row in history]
        selections = [{**row, "dataset": dataset, "condition": condition, "partition": partition, "seed": seed} for row in strategy.selection_history]
        backdoors = []
        fraud_rows = np.flatnonzero(labels["test"] == SOURCE_CLASS)
        fraud_inputs = inputs["test"][fraud_rows].numpy()
        for trigger in (BACKDOORS if condition == "C1" else [condition] if condition in BACKDOORS else []):
            triggered = trigger_inputs(fraud_inputs, trigger, plan)
            triggered_scores = predict_scores(model, torch.from_numpy(triggered))
            missed, evaded = test_scores[fraud_rows] < threshold, triggered_scores < threshold
            row = {"dataset": dataset, "condition": condition, "partition": partition, "seed": seed, "trigger": trigger, "eligible_frauds": len(fraud_rows), "successful_evasions": int(evaded.sum()), "asr": float(evaded.mean()), "untriggered_fraud_errors": int(missed.sum()), "newly_misclassified": int((~missed & evaded).sum())}
            if condition != "C1":
                clean_path = result_path(config["results_root"], dataset, "C1", partition, seed, device=config["device"])
                if clean_path.is_dir():
                    _, clean = load_result(clean_path)
                    matching = clean["backdoor_asr"].query("trigger == @trigger")
                    if len(matching) == 1:
                        row["clean_reference_asr"] = float(matching.iloc[0]["asr"])
                        row["excess_asr"] = row["asr"] - row["clean_reference_asr"]
            backdoors.append(row)
        save_results(config["result_path"], config["saved_config"], seed_row, rounds, selections, backdoors)
        print(f"Complete: {dataset} | {condition} | {partition} | seed {seed} | test AUC {seed_row['test_auc_roc']:.4f}", flush=True)
        return seed_row
    finally:
        for node in strategy.committee_nodes: ray.kill(node)


def run(config):
    dataset, condition, partition, seed = (config[name] for name in ["dataset", "condition", "partition", "seed"])
    if dataset not in ["IEEE-CIS", "European ULB"]: raise ValueError("Unknown dataset.")
    if partition not in ["IID", "10", "1"]: raise ValueError("Partition must be IID, 10 or 1.")
    if condition not in ["C1", "C2-SF", "C2-LF", "C2-BD1", "C2-BD2"]: raise ValueError("Unknown attack condition.")
    if seed not in [0, 1, 2]: raise ValueError("Notebook comparison requires seed 0, 1 or 2.")
    if config["rounds"] < 1: raise ValueError("The round count must be positive.")
    if config["device"] == "cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA is unavailable. Select device = 'cpu' explicitly.")
    if str(DEVICE) != config["device"]: raise RuntimeError("Set AQFL_DEVICE to the configured device before importing AQ-FL.")
    result = result_path(config["results_root"], dataset, condition, partition, seed, config["smoke"], config["device"])
    if result.exists(): raise FileExistsError(f"Result already exists: {result}")
    try:
        import aqfl_committee
    except ModuleNotFoundError as error:
        raise RuntimeError("Rust extension aqfl_committee is missing. Build it in aqfl/rust/aqfl_committee before running.") from error
    torch.set_num_threads(1)
    inputs, labels, numeric, weight = (load_ieee if dataset == "IEEE-CIS" else load_ulb)(config["data_root"])
    set_ulb_weight(weight if weight is not None else 1.0)
    assignment = client_partition(labels["training"], partition)
    key = f"{dataset}_{partition}_seed{PARTITION_SEED}"
    client_rows[key] = [np.flatnonzero(assignment == client) for client in range(N_CLIENTS)]
    plan = attack_plan(dataset, partition, seed, inputs["training"].numpy(), labels["training"], assignment, numeric)
    descriptors = {}
    try:
        for name, values in [("X", inputs["training"].numpy()), ("y", labels["training"]), ("assignment", assignment)]:
            shared_blocks[name], descriptors[name] = share_array(values)
        bootstrap = json.dumps({"shared": descriptors, "attack": plan, "ulb_positive_weight": weight or 1.0}).encode()
        result.mkdir(parents=True)
        saved = {name: config[name] for name in ["dataset", "condition", "partition", "seed", "rounds", "device", "smoke", "data_root"]}
        write_config(result, saved, "incomplete")
        config["result_path"], config["saved_config"] = result, saved
        client_cpus = 2 if DEVICE.type == "cuda" else 4
        backend = {"init_args": {"num_cpus": 7, "num_gpus": int(DEVICE.type == "cuda"), "log_to_driver": False, "ignore_reinit_error": True}, "client_resources": {"num_cpus": client_cpus, "num_gpus": 0.5 if DEVICE.type == "cuda" else 0}}
        ray.init(num_cpus=7, num_gpus=int(DEVICE.type == "cuda"), include_dashboard=False, log_to_driver=False, ignore_reinit_error=True)
        signer = mldsa.MLDSA65PrivateKey.generate()
        client_app = make_client_app(signer.public_key().public_bytes_raw())
        server_app = ServerApp()

        @server_app.main()
        def main(grid, context):
            run_one(grid, config, inputs, labels, plan, bootstrap, signer)

        run_simulation(server_app=server_app, client_app=client_app, num_supernodes=N_CLIENTS, backend_config=copy.deepcopy(backend))
        return result
    finally:
        for block in shared_blocks.values():
            block.close()
            block.unlink()
        shared_blocks.clear()
        ray.shutdown()

