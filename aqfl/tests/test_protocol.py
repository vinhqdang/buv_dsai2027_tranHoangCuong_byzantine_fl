import unittest

import numpy as np
from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives.asymmetric import mldsa, mlkem
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from aqfl.crypto import application_bytes, open_from_sender, seal_for_recipient
from aqfl.defence import select_updates
from aqfl.secure_aggregation import decode_aggregate, encode_update, selected_mask
from aqfl.sketch import projection_matrix, projection_matrices, quantise_sketch


class ProtocolChecks(unittest.TestCase):
    def test_post_quantum_messages(self):
        recipient = mlkem.MLKEM768PrivateKey.generate()
        signer = mldsa.MLDSA65PrivateKey.generate()
        shared, capsule = recipient.public_key().encapsulate()
        self.assertEqual(shared, recipient.decapsulate(capsule))
        message = seal_for_recipient([3] * 512, recipient.public_key().public_bytes_raw(), signer, "test", 1, 0, 1, "client-sketch-share")
        public = signer.public_key().public_bytes_raw()
        self.assertEqual(open_from_sender(message, recipient, public, "test", 1, 0, 1, "client-sketch-share", 512), [3] * 512)
        altered = dict(message)
        altered["ciphertext"] = message["ciphertext"][:-1] + bytes([message["ciphertext"][-1] ^ 1])
        with self.assertRaises((InvalidSignature, InvalidTag)):
            open_from_sender(altered, recipient, public, "test", 1, 0, 1, "client-sketch-share", 512)
        with self.assertRaises(InvalidSignature):
            open_from_sender(message, recipient, public, "test", 2, 0, 1, "client-sketch-share", 512)
        with self.assertRaises(InvalidSignature): signer.public_key().verify(message["signature"], b"wrong message")
        key, nonce, aad = bytes(32), bytes(12), b"test"
        ciphertext = AESGCM(key).encrypt(nonce, b"payload", aad)
        self.assertEqual(AESGCM(key).decrypt(nonce, ciphertext, aad), b"payload")
        with self.assertRaises(InvalidTag): AESGCM(key).decrypt(nonce, ciphertext[:-1] + bytes([ciphertext[-1] ^ 1]), aad)

    def test_committee_distance_and_reduction(self):
        import aqfl_committee as rust
        values = np.arange(10 * 512, dtype=np.int64).reshape(10, 512) % 101 - 50
        owned = [[] for _ in range(3)]
        for row in values:
            for member, share in enumerate(rust.share(row.tolist())): owned[member].append(share)
        quadratic = [rust.local_distances(shares) for shares in owned]
        reshared = [rust.reshare(row) for row in quadratic]
        reduced = [rust.reduce([reshared[sender][member] for sender in range(3)]) for member in range(3)]
        recovered = rust.reconstruct_distances(*reduced)
        expected = [int(np.sum((values[left] - values[right]) ** 2)) for left in range(10) for right in range(left + 1, 10)]
        self.assertEqual(recovered, expected)
        self.assertEqual(rust.reconstruct(owned[0][0][0], owned[1][0][0]), int(values[0, 0]) % (2**61 - 1))

    def test_projection_selection_and_masks(self):
        first = projection_matrix(29).cpu().numpy().copy()
        projection_matrices.clear()
        self.assertTrue(np.array_equal(first, projection_matrix(29).cpu().numpy()))
        self.assertEqual(quantise_sketch(np.zeros(512)).shape, (512,))
        distances = np.full((10, 10), 100.0)
        distances[:8, :8] = 1.0
        np.fill_diagonal(distances, 0)
        self.assertEqual(set(select_updates(distances)), set(range(8)))
        selected = [0, 2, 4]
        keys = [{}, {}, {}, {}, {}]
        for left in selected:
            for right in selected:
                if left < right: keys[left][right] = keys[right][left] = bytes([left + right]) * 32
        updates = [np.array([0.1, -0.2]), np.array([0.2, 0.3]), np.array([0.3, 0.1])]
        counts = [11, 13, 17]
        encoded = [encode_update(update, count) for update, count in zip(updates, counts)]
        masked = [selected_mask(value, client, selected, keys[client], "test", 1) for client, value in zip(selected, encoded)]
        total = np.sum(masked, axis=0, dtype=np.uint64)
        self.assertTrue(np.array_equal(total, np.sum(encoded, axis=0, dtype=np.uint64)))
        self.assertLess(np.max(np.abs(decode_aggregate(total, sum(counts)) - np.average(updates, axis=0, weights=counts))), 1 / (2**20))
        self.assertGreater(application_bytes({"ciphertext": b"123"}), 3)


if __name__ == "__main__": unittest.main()
