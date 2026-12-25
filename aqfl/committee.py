import time
import numpy as np
import ray
from .settings import N_CLIENTS, COMMITTEE_SIZE, SKETCH_DIM, SKETCH_SCALE
from .crypto import application_bytes, seal_for_recipient, open_from_sender

# Committee actors reserve three CPU slots beside the two GPU client workers.
@ray.remote(num_cpus=1, num_gpus=0)
class CommitteeNode:
    def __init__(self, member, session):
        from cryptography.hazmat.primitives.asymmetric import mldsa, mlkem
        import aqfl_committee
        self.rust = aqfl_committee
        self.member, self.session = member, session
        self.kem = mlkem.MLKEM768PrivateKey.generate()
        self.sign = mldsa.MLDSA65PrivateKey.generate()
        self.shares, self.inbox, self.reduced = {}, {}, {}

    def public_keys(self):
        return self.kem.public_key().public_bytes_raw(), self.sign.public_key().public_bytes_raw()

    def receive_client_share(self, client, message, signer, round_number):
        self.shares[client] = open_from_sender(message, self.kem, signer, self.session, round_number, client, self.member, "client-sketch-share", SKETCH_DIM)

    def prepare_distances(self):
        if set(self.shares) != set(range(N_CLIENTS)): raise RuntimeError("A committee share is missing.")
        self.quadratic = self.rust.local_distances([self.shares[client] for client in range(N_CLIENTS)])

    def receive_reshare(self, sender, message, signer, round_number):
        self.inbox[sender] = open_from_sender(message, self.kem, signer, self.session, round_number, sender, self.member, "committee-reshare", 45)

    def reshare_to_peers(self, peers, public_keys, round_number):
        reshared = self.rust.reshare(self.quadratic)
        del self.quadratic
        count, deliveries = 0, []
        for peer in range(COMMITTEE_SIZE):
            message = seal_for_recipient(reshared[peer], public_keys[peer][0], self.sign, self.session, round_number, self.member, peer, "committee-reshare")
            if peer == self.member: self.receive_reshare(self.member, message, public_keys[self.member][1], round_number)
            else:
                count += application_bytes(message) + application_bytes({"sender-sign-public": public_keys[self.member][1]})
                deliveries.append(peers[peer].receive_reshare.remote(self.member, message, public_keys[self.member][1], round_number))
        ray.get(deliveries)
        return count

    def receive_reduced(self, sender, message, signer, round_number):
        self.reduced[sender] = open_from_sender(message, self.kem, signer, self.session, round_number, sender, 0, "committee-reduced-share", 45)

    def reduce_to_coordinator(self, coordinator, public_keys, round_number):
        if set(self.inbox) != set(range(COMMITTEE_SIZE)): raise RuntimeError("A degree-reduction message is missing.")
        values = self.rust.reduce([self.inbox[sender] for sender in range(COMMITTEE_SIZE)])
        self.shares, self.inbox = {}, {}
        message = seal_for_recipient(values, public_keys[0][0], self.sign, self.session, round_number, self.member, 0, "committee-reduced-share")
        if self.member == 0: self.receive_reduced(0, message, public_keys[0][1], round_number)
        else: ray.get(coordinator.receive_reduced.remote(self.member, message, public_keys[self.member][1], round_number))
        return 0 if self.member == 0 else application_bytes(message) + application_bytes({"sender-sign-public": public_keys[self.member][1]})

    def matrix_message(self, server_public, round_number):
        if self.member != 0 or set(self.reduced) != set(range(COMMITTEE_SIZE)): raise RuntimeError("Distance reconstruction is incomplete.")
        distances = self.rust.reconstruct_distances(*(self.reduced[sender] for sender in range(COMMITTEE_SIZE)))
        self.reduced = {}
        return seal_for_recipient(distances, server_public, self.sign, self.session, round_number, 0, -1, "committee-distance-matrix")

def committee_distances(nodes, public_keys, client_messages, client_signers, server_kem, session, round_number):
    started = time.perf_counter()
    deliveries = []
    forwarded_bytes = 0
    for client, messages in enumerate(client_messages):
        if len(messages) != COMMITTEE_SIZE: raise RuntimeError("Client committee message set is incomplete.")
        for member, node in enumerate(nodes):
            forwarded_bytes += application_bytes(messages[member]) + application_bytes({"client-sign-public": client_signers[client]})
            deliveries.append(node.receive_client_share.remote(client, messages[member], client_signers[client], round_number))
    ray.get(deliveries)
    ray.get([node.prepare_distances.remote() for node in nodes])
    compute_ms = (time.perf_counter() - started) * 1000
    started = time.perf_counter()
    roster_bytes = sum(application_bytes({"kem-public": kem, "sign-public": sign}) for kem, sign in public_keys)
    forwarded_bytes += 2 * COMMITTEE_SIZE * roster_bytes
    peer_bytes = 0
    for node in nodes: peer_bytes += ray.get(node.reshare_to_peers.remote(nodes, public_keys, round_number))
    for node in nodes: peer_bytes += ray.get(node.reduce_to_coordinator.remote(nodes[0], public_keys, round_number))
    server_public = server_kem.public_key().public_bytes_raw()
    forwarded_bytes += application_bytes({"server-kem-public": server_public})
    matrix_message = ray.get(nodes[0].matrix_message.remote(server_public, round_number))
    matrix_bytes = application_bytes(matrix_message)
    values = open_from_sender(matrix_message, server_kem, public_keys[0][1], session, round_number, 0, -1, "committee-distance-matrix", 45)
    matrix = np.zeros((N_CLIENTS, N_CLIENTS), dtype=np.float64)
    for (left, right), value in zip(((i, j) for i in range(N_CLIENTS) for j in range(i + 1, N_CLIENTS)), values): matrix[left, right] = matrix[right, left] = value / SKETCH_SCALE**2
    return matrix, compute_ms, (time.perf_counter() - started) * 1000, forwarded_bytes, peer_bytes, matrix_bytes

