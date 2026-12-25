"""Offline recovery tests with a miniature FeO cell."""
import json
from unittest.mock import patch

import httpx

from crystal_resolver.catalog import Database
from crystal_resolver.catalog_worker import Snapshot, acquire
from crystal_resolver.native_cod import recover
from crystal_resolver.search import COD_BASE_URL, OptimadeSearch

CIF = """data_1000001
_cell_length_a 4
_cell_length_b 4
_cell_length_c 4
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M 'P 1'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
Fe1 Fe 0 0 0
O1 O 0.5 0.5 0.5
"""


def _serve(request):
    if request.url.scheme == "https":
        raise httpx.ConnectError("offline")
    if request.url.path.endswith("result.php"):
        params = request.url.params
        if "formula" not in params:
            assert params["el1"] == "Fe" and params["el2"] == "O"
            assert params["strictmin"] == params["strictmax"] == "2"
        return httpx.Response(200, json=[{"file": "1000001", "robs": "0.03"},
                                         {"file": "1000002"}, {"file": "../abc"}])
    if request.url.path.endswith("1000001.cif"):
        return httpx.Response(200, text=CIF)
    return httpx.Response(200, text=CIF.replace("O1 O", "S1 S"))


def test_native_recovery():
    for mode, value in [("elements", ["Fe", "O"]), ("formula", "FeO")]:
        snapshots = []
        recover(mode, value, 10, "ConnectError", snapshots.append,
                transport=httpx.MockTransport(_serve))
        data = snapshots[-1]
        assert [r["structure_id"] for r in data["records"]] == ["1000001"]
        assert data["records"][0]["attributes"]["_cod_robs"] == .03
        assert data["reports"][COD_BASE_URL]["possibly_truncated"]
        assert data["reports"][COD_BASE_URL]["failed_cifs"] == 1
        assert data["records"][0]["resource"]["url"].startswith("http://")
        json.dumps(data, allow_nan=False)


def test_empty_is_not_failure(tmp_path):
    db = Database("cod", "COD", "cod", COD_BASE_URL)

    def empty(search, value):
        search.provider_reports[COD_BASE_URL] = {"retrieved": 0}
        return "", []

    with patch.object(OptimadeSearch, "search_elements", empty):
        states = acquire(tmp_path, [db], "elements", ["Fe", "O"], 5)
    assert states[0]["state"] == "received"
    assert not Snapshot(tmp_path, [db], states).provider_errors


def test_hung_optimade_switches_to_native(tmp_path):
    import time

    db = Database("cod", "COD", "cod", COD_BASE_URL)

    def hung(*args):
        time.sleep(10)

    def native(mode, value, limit, prior, save):
        save(dict(records=[], targets={}, notes=[prior], errors={},
                  reports={COD_BASE_URL: {"retrieved": 0, "endpoint": "native"}}))

    with patch.object(OptimadeSearch, "search_elements", hung), \
         patch("crystal_resolver.native_cod.recover", native):
        states = acquire(tmp_path, [db], "elements", ["Fe"], 10, per_provider=2)
    assert Snapshot(tmp_path, [db], states).provider_reports[COD_BASE_URL]["endpoint"] == "native"


def test_reported_connect_error_recovers(tmp_path):
    db = Database("cod", "COD", "cod", COD_BASE_URL)

    def failed(search, value):
        search.provider_errors[COD_BASE_URL] = "ConnectError | RemoteProtocolError"
        return "", []

    def native(mode, value, limit, prior, save):
        assert "RemoteProtocolError" in prior
        save(dict(records=[dict(provider="cod", provider_url="http://www.crystallography.net/cod/result.php",
                                structure_id="1000001", attributes={}, resource={})],
                  targets={}, notes=[prior], errors={}, reports={COD_BASE_URL: {"retrieved": 1}}))

    with patch.object(OptimadeSearch, "search_elements", failed), \
         patch("crystal_resolver.native_cod.recover", native):
        states = acquire(tmp_path, [db], "elements", ["Fe", "O"], 10)
    snapshot = Snapshot(tmp_path, [db], states)
    assert not snapshot.provider_errors
    assert snapshot.records[0].key == "cod:1000001"
