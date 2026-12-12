"""Canonical registry digest: one snapshot, two independent verifications.

The producer forms one snapshot and hands the same bytes to SPATIAL_FACTS_JSON
and to the Resolved Cinematic Scene.  The consumer hashes the registry it
actually received and compares that digest with the digest the RCS declares.
These tests cover the digest itself and the producer/consumer agreement on the
hash-consistent LAB-03 package.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import unittest

from director_fixtures import build_take, base_spec
from spatial_director.semantic_v2.contract import ContractError, contract_from_registry, dump_contract
from spatial_director.semantic_v2.facts import registry_from_json, registry_to_json
from spatial_director.semantic_v2.prompt_contract import build_contract_from_sources
from spatial_director.semantic_v2.registry_digest import (canonical_json_bytes, payload_sha256,
                                                           registry_sha256, registry_snapshot,
                                                           verify_registry)

ROOT = Path(__file__).resolve().parent.parent
RCS = ROOT / 'artifacts/LAB03_RCS_v21_CONSISTENT.txt'
FACTS = ROOT / 'artifacts/LAB03_SPATIAL_FACTS_CONSISTENT.json'


def _reversed_keys(value):
    """Recursively rebuild every mapping with the opposite key insertion order."""
    if isinstance(value, dict):
        return {key: _reversed_keys(value[key]) for key in reversed(list(value))}
    if isinstance(value, list):
        return [_reversed_keys(item) for item in value]
    return value


class DigestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        registry, _ = build_take(base_spec())
        cls.registry = registry
        cls.snapshot = registry_snapshot(registry)

    def test_digest_is_deterministic(self):
        self.assertEqual(registry_sha256(self.registry), registry_sha256(self.registry))
        self.assertEqual(payload_sha256(self.snapshot), payload_sha256(self.snapshot))
        self.assertEqual(len(payload_sha256(self.snapshot)), 64)

    def test_digest_is_independent_of_json_key_order(self):
        reordered = _reversed_keys(self.snapshot)
        self.assertNotEqual(list(reordered), list(self.snapshot))
        self.assertEqual(payload_sha256(reordered), payload_sha256(self.snapshot))
        # The bytes are canonical, so an equivalent mapping prints identically.
        self.assertEqual(canonical_json_bytes(reordered), canonical_json_bytes(self.snapshot))

    def test_digest_tracks_array_order(self):
        reordered = copy.deepcopy(self.snapshot)
        reordered['facts'] = list(reversed(reordered['facts']))
        self.assertNotEqual(payload_sha256(reordered), payload_sha256(self.snapshot))

    def test_one_changed_spatial_value_is_detected(self):
        changed = copy.deepcopy(self.snapshot)
        fact = next(item for item in changed['facts']
                    if item.get('predicate') == 'physical_position')
        value = dict(fact['value'])
        value['x_m'] = float(value['x_m']) + 0.001
        fact['value'] = value
        self.assertNotEqual(payload_sha256(changed), payload_sha256(self.snapshot))
        with self.assertRaises(ValueError) as raised:
            verify_registry(changed, payload_sha256(self.snapshot))
        self.assertIn('REGISTRY_MISMATCH', str(raised.exception))

    def test_contract_carries_the_exact_snapshot(self):
        contract = contract_from_registry(self.registry)
        self.assertEqual(contract['registry'], self.snapshot)
        self.assertEqual(contract['sha256'], payload_sha256(self.snapshot))
        self.assertEqual(json.loads(dump_contract(contract))['sha256'], contract['sha256'])

    def test_round_trip_of_the_canonical_snapshot_is_byte_stable(self):
        reparsed = registry_from_json(self.snapshot)
        self.assertEqual(registry_to_json(reparsed), self.snapshot)
        self.assertEqual(payload_sha256(registry_snapshot(reparsed)),
                         payload_sha256(self.snapshot))


@unittest.skipUnless(RCS.exists() and FACTS.exists(),
                     'the hash-consistent LAB-03 package is not present')
class ConsistentPackageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rcs = RCS.read_text(encoding='utf-8')
        cls.facts = FACTS.read_text(encoding='utf-8')
        cls.contract, cls.registry, cls.card = build_contract_from_sources(cls.rcs, cls.facts)

    def test_the_package_is_verified_without_an_archive_exception(self):
        self.assertEqual(self.contract.source_status, 'VERIFIED')
        self.assertEqual(self.contract.registry_sha256, self.contract.rcs_registry_sha256)
        self.assertEqual(dict(self.contract.checks)['rcs_registry_hash_matches'], True)

    def test_the_rcs_declares_the_digest_of_the_received_registry(self):
        declared = dict(self.card.context_header)['REGISTRY_SHA256']
        payload = json.loads(self.facts)['registry']
        # Independent consumer-side hash of the bytes received.
        self.assertEqual(declared, payload_sha256(payload))

    def test_the_rcs_never_hashes_its_relabeled_copy(self):
        # Root cause of the old mismatch: the card relabels names for English output.
        from spatial_director.resolved_cinematic_scene import _prepare
        prepared = _prepare(self.registry).registry
        declared = dict(self.card.context_header)['REGISTRY_SHA256']
        self.assertEqual(declared, registry_sha256(self.registry))
        self.assertNotEqual(registry_sha256(prepared), declared)

    def test_a_changed_spatial_value_breaks_the_pair(self):
        from spatial_director.semantic_v2.registry_digest import payload_sha256
        data = json.loads(self.facts)
        fact = next(item for item in data['registry']['facts']
                    if item.get('predicate') == 'physical_position')
        value = dict(fact['value'])
        value['x_m'] = float(value['x_m']) + 0.01
        fact['value'] = value
        # Keep the contract internally consistent: the mismatch must be found by
        # comparing the received registry with the digest the RCS declares.
        data['sha256'] = payload_sha256(data['registry'])
        tampered = json.dumps(data, ensure_ascii=False)
        with self.assertRaises(ContractError) as raised:
            build_contract_from_sources(self.rcs, tampered)
        self.assertIn('not hash-matched', str(raised.exception))
        self.assertIn('REGISTRY_MISMATCH', str(raised.exception))

    def test_a_changed_rcs_digest_breaks_the_pair(self):
        tampered = self.rcs.replace(
            'REGISTRY_SHA256=' + self.contract.registry_sha256,
            'REGISTRY_SHA256=' + '0' * 64, 1)
        with self.assertRaises(ContractError):
            build_contract_from_sources(tampered, self.facts)

    def test_the_old_archive_pair_is_still_reported_as_a_mismatch(self):
        old_rcs = ROOT / 'fixtures/protected_lab03_rcs_v21.txt'
        old_facts = ROOT / 'fixtures/director_spatial_facts.json'
        if not (old_rcs.exists() and old_facts.exists()):
            self.skipTest('the old archive is not present')
        contract, _, _ = build_contract_from_sources(
            old_rcs.read_text(encoding='utf-8'), old_facts.read_text(encoding='utf-8'),
            allow_registry_mismatch=True)
        self.assertEqual(contract.source_status, 'REGISTRY_MISMATCH')
        with self.assertRaises(ContractError):
            build_contract_from_sources(old_rcs.read_text(encoding='utf-8'),
                                        old_facts.read_text(encoding='utf-8'))

    def test_the_contract_is_deterministic_across_hash_seeds(self):
        import os
        import subprocess
        import sys
        script = (
            'import sys; R=sys.argv[1]; N=sys.argv[2]; sys.path[:0]=[N, N + "/tests", R]; '
            'from pathlib import Path; '
            'from spatial_director.semantic_v2.prompt_contract import '
            'build_contract_from_sources, serialize_prompt_contract; '
            'a=Path(sys.argv[2]) / "artifacts/LAB03_RCS_v21_CONSISTENT.txt"; '
            'b=Path(sys.argv[2]) / "artifacts/LAB03_SPATIAL_FACTS_CONSISTENT.json"; '
            'c,_,_=build_contract_from_sources(a.read_text(encoding="utf-8"), '
            'b.read_text(encoding="utf-8")); '
            'print(c.contract_sha256)')
        root = str(ROOT.parents[2])
        digests = []
        for seed in ('1', '4242'):
            env = dict(os.environ, PYTHONHASHSEED=seed)
            done = subprocess.run([sys.executable, '-c', script, root, str(ROOT)],
                                  capture_output=True, text=True, env=env, timeout=600)
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            digests.append(done.stdout.strip().splitlines()[-1])
        self.assertEqual(digests[0], digests[1])
        self.assertEqual(digests[0], self.contract.contract_sha256)


if __name__ == '__main__':
    unittest.main()
