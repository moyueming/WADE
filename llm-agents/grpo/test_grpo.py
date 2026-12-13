import pytest
import torch
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))


@pytest.mark.parametrize("folder", [
    "grpo/phase-one", "reward-ablations/atena-style", "reward-ablations/curiosity",
    "supervision/pair-gate", "supervision/refresh-collect",
])
def test_galaxy_missing_values(tmp_path, folder):
    import runpy
    root = Path(__file__).resolve().parents[1]
    loader = runpy.run_path(str(root / folder / "galaxy_store.py"))["GalaxyStore"]
    csv = tmp_path / "galaxies.csv"
    csv.write_text("objID,u,g,r,i,z,petroRad_r,redshift\n" + "".join(
        f"{i},{i},{i},{r},{i},{i},{i},{i}\n" for i, r in enumerate([-9999, 10, 20, 30, 40])
    ))
    store = loader.from_csv(csv, n_bins=2)
    assert store.bin_edges["r"][1] == 25
    assert [group.row_count for group in store.facet(store.root(), "r")] == [2, 2]
    assert sum(group.row_count for group in store.facet(store.root(), "g")) == 5
    if folder == "supervision/pair-gate":
        archived = root / "grpo/phase-two/frozen/galaxy_store.py"
        original = runpy.run_path(str(archived))["GalaxyStore"].from_csv(csv, n_bins=2)
        replay = loader.from_csv(csv, n_bins=2, replay_v1=True)
        assert replay.bin_edges == original.bin_edges
        assert replay.bin_edges["r"][1] == 20


def test_group_relative_process_returns():
    assert Path(__file__).with_name("grpo.py").exists(), "missing GRPO objective"
    from grpo import advantages
    a = advantages([[1,1],[1,-1],[1,1],[1,-1]])
    assert a[0] == pytest.approx([1,1])
    assert a[1] == pytest.approx([-1,-1])
    assert advantages([[1,1]]*4) == [[0,0]]*4
    with pytest.raises(ValueError):
        advantages([[1],[float("nan")],[1],[1]])


def test_token_clip_and_length_normalization():
    assert Path(__file__).with_name("grpo.py").exists(), "missing token objective"
    from grpo import token_loss
    lp = torch.tensor(0.,requires_grad=True)
    token_loss(lp,0.,1.,2).backward()
    assert lp.grad.item() == pytest.approx(-1/8)
    lp.grad = None
    token_loss(lp,-1.,1.,2).backward()
    assert lp.grad.item() == 0.


def test_prefix_update_and_replay_check():
    from grpo import backward, distribution
    from types import SimpleNamespace
    class Body(torch.nn.Module):
        def forward(self,input_ids,**kw):
            return SimpleNamespace(last_hidden_state=torch.nn.functional.one_hot(input_ids,3).float().cumsum(1))
    net = SimpleNamespace(model=Body(),lm_head=torch.nn.Linear(3,3))
    p,a = [0,1],[1,2]
    with torch.no_grad():
        old = [distribution(net,p+a[:j],"cpu")[t].item() for j,t in enumerate(a)]
    opt = torch.optim.AdamW(net.lm_head.parameters(),lr=.01)
    before = net.lm_head.weight.detach().clone()
    backward(net,(p,a,old),1.,"cpu",check=True)
    backward(net,(p,a,old),1.,"cpu")
    opt.step()
    assert not torch.equal(before,net.lm_head.weight)
    with pytest.raises(RuntimeError,match="ratio mismatch"):
        backward(net,(p,a,[-50.,-50.]),1.,"cpu",check=True)


def test_full_feedback_checks_input_and_pair(tmp_path):
    import json
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"src"))
    from feedback import provenance
    from kreda.rl.io import file_hash, publication
    m = dict(schema="kreda-llm-feedback-v1",base_model="Qwen3.5-9B",split="training-only",supervision_seeds=[41001])
    for kind in ("reward","potential"):
        with publication(tmp_path/kind) as folder:
            (folder/"encoder.json").write_text("{}")
            (folder/"model.pt").write_bytes(b"fixture")
            (folder/"metadata.json").write_text(json.dumps(dict(version="grade-model-v1",kind=kind,
                                                      reward_sha256=m.get("reward_sha256"))))
        m[kind+"_sha256"] = file_hash(folder/"files.json")
    manifest = tmp_path/"provenance.json"
    manifest.write_text(json.dumps(m))
    assert provenance(tmp_path) == m
    manifest.write_text(json.dumps(dict(m,supervision_seeds=[31050])))
    with pytest.raises(ValueError,match="ineligible"):
        provenance(tmp_path)
    manifest.write_text(json.dumps(m))
    (tmp_path/"reward/model.pt").write_bytes(b"other")
    with pytest.raises(ValueError,match="hash mismatch"):
        provenance(tmp_path)
