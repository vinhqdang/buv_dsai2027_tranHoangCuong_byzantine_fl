import hashlib
import json
import secrets
import numpy as np
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import mldsa, mlkem
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

def derive_key(shared_secret, session, purpose):
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=session.encode(), info=purpose).derive(shared_secret)

def server_registration_message(session, kem_public):
    return b"C5 server registration|" + session.encode() + kem_public

def client_registration_message(session, client, kem_public, sign_public):
    return f"C5 client registration|{session}|{client}|".encode() + kem_public + sign_public

def roster_message(session, kem_public_keys, sign_public_keys):
    roster = {"session": session, "kem": [key.hex() for key in kem_public_keys], "sign": [key.hex() for key in sign_public_keys]}
    return json.dumps(roster, sort_keys=True, separators=(",", ":")).encode()

def client_server_kem_message(session, client, ciphertext):
    return f"C5 client-server KEM|{session}|{client}|".encode() + ciphertext

def pair_kem_message(session, sender, recipient, ciphertext):
    return f"C5 pairwise KEM|{session}|{sender}|{recipient}|".encode() + ciphertext

def pair_confirmation_message(session, low, high):
    return f"C5 pair confirmation|{session}|{low}|{high}".encode()

def server_confirmation_message(session, client):
    return f"C5 transport confirmation|{session}|{client}".encode()

def pair_relay_message(session, senders, recipients, ciphertexts, signatures, confirmations):
    fields = [session, [int(value) for value in senders], [int(value) for value in recipients], [value.hex() for value in ciphertexts], [value.hex() for value in signatures], [value.hex() for value in confirmations]]
    return json.dumps(fields, separators=(",", ":")).encode()

def make_aad(session, dataset, condition, partition, seed, round_number, client, direction):
    fields = [session, dataset, condition, partition, int(seed), int(round_number), int(client), direction]
    return json.dumps(fields, separators=(",", ":")).encode()

def round_nonce(session, round_number):
    return hashlib.sha256(session.encode()).digest()[:8] + int(round_number).to_bytes(4, "big")

def application_bytes(fields):
    size = 0
    for name, value in fields.items():
        size += len(str(name).encode())
        if isinstance(value, bytes):
            size += len(value)
        elif isinstance(value, (list, tuple)):
            size += sum(len(item) if isinstance(item, bytes) else len(str(item).encode()) for item in value)
        else:
            size += len(str(value).encode())
    return size

def committee_aad(session, round_number, sender, recipient, purpose):
    return json.dumps([session, int(round_number), int(sender), int(recipient), purpose], separators=(",", ":")).encode()

def seal_for_recipient(values, recipient_public, signer, session, round_number, sender, recipient, purpose):
    from cryptography.hazmat.primitives.asymmetric import mlkem
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    shared, capsule = mlkem.MLKEM768PublicKey.from_public_bytes(recipient_public).encapsulate()
    aad = committee_aad(session, round_number, sender, recipient, purpose)
    nonce = secrets.token_bytes(12)
    ciphertext = AESGCM(derive_key(shared, session, aad)).encrypt(nonce, np.asarray(values, dtype="<u8").tobytes(), aad)
    return {"capsule": capsule, "aad": aad, "nonce": nonce, "ciphertext": ciphertext, "signature": signer.sign(aad + capsule + nonce + ciphertext)}

def open_from_sender(message, recipient_private, sender_public, session, round_number, sender, recipient, purpose, expected_count):
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric import mldsa
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    aad = committee_aad(session, round_number, sender, recipient, purpose)
    if message["aad"] != aad or len(message["nonce"]) != 12:
        raise InvalidSignature("Committee message metadata mismatch.")
    mldsa.MLDSA65PublicKey.from_public_bytes(sender_public).verify(message["signature"], aad + message["capsule"] + message["nonce"] + message["ciphertext"])
    shared = recipient_private.decapsulate(message["capsule"])
    plaintext = AESGCM(derive_key(shared, session, aad)).decrypt(message["nonce"], message["ciphertext"], aad)
    if len(plaintext) != expected_count * 8:
        raise ValueError("Committee message has the wrong length.")
    return np.frombuffer(plaintext, dtype="<u8").tolist()

def committee_roster_message(session, kem_public, sign_public):
    return b"C6 committee roster|" + session.encode() + b"".join(kem_public) + b"".join(sign_public)

