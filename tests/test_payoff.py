import importlib.util
import pathlib

spec = importlib.util.spec_from_file_location(
    "payoff", pathlib.Path(__file__).resolve().parents[1] / "src" / "agentic_rag_router" / "payoff.py")
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)

COST = {"cheap": 1.0, "strong": 10.0}


def test_oracle_uses_cheapest_correct_agent():
    rows = [{"cheap": 1, "strong": 1}, {"cheap": 0, "strong": 1}, {"cheap": 0, "strong": 0}]
    acc, c = P.oracle(rows, COST)
    assert acc == 2 / 3 and c == (1 + 10 + 1) / 3


def test_no_headroom_when_strong_agent_covers_cheap():
    rows = [{"cheap": 1, "strong": 1}] * 5 + [{"cheap": 0, "strong": 1}] * 5
    txt = P.report(rows, COST)
    assert "Headroom for a router: +" in txt


def test_verdict_when_agents_are_complementary():
    rows = [{"cheap": 1, "strong": 0}] * 5 + [{"cheap": 0, "strong": 1}] * 5
    txt = P.report(rows, COST)
    assert "there is room" in txt


def test_verdict_when_routing_cannot_help():
    rows = [{"cheap": 1, "strong": 1}] * 9 + [{"cheap": 0, "strong": 0}]
    assert "cannot pay off" in P.report(rows, COST)


def test_cli(tmp_path, capsys):
    f = tmp_path / "o.csv"
    f.write_text("id,cheap,strong\n1,1,1\n2,0,1\n")
    P.main([str(f), "--cost", "cheap=1,strong=10"])
    assert "Oracle" in capsys.readouterr().out
