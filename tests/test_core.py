import unittest

from docugraph.answer import NOT_FOUND, parse_citations
from docugraph.eval.faithfulness import faithfulness
from docugraph.index.graph import GraphStore, norm
from docugraph.ingest.chunker import chunk_blocks
from docugraph.ingest.parser import overlap_ratio, rows_to_md
from docugraph.llm import parse_json
from docugraph.models import Block, Chunk
from docugraph.retrieval import Retrieved, rrf


class ChunkerTests(unittest.TestCase):
    def test_tables_stay_whole_and_pages_separate(self):
        bl = [
            Block("d", 1, (0, 0, 1, 1), "a" * 500),
            Block("d", 1, (0, 2, 1, 3), "b" * 500),
            Block("d", 1, (0, 4, 1, 5), "| x | y |", "table"),
            Block("d", 2, (0, 0, 1, 1), "page two"),
        ]
        ch = chunk_blocks(bl, 900)
        self.assertEqual([c.id for c in ch], ["d:p1:c0", "d:p1:c1", "d:p1:c2", "d:p2:c0"])
        self.assertEqual([c.kind for c in ch], ["text", "text", "table", "text"])
        self.assertEqual(len(ch[0].boxes), 1)

    def test_empty_blocks_dropped(self):
        self.assertEqual(chunk_blocks([Block("d", 1, (0, 0, 1, 1), "   ")]), [])


class ParserHelperTests(unittest.TestCase):
    def test_rows_to_md_pads_and_cleans(self):
        md = rows_to_md([["Item", "Value"], ["Fee\n(USD)", None], ["x"]])
        self.assertEqual(md.splitlines()[0], "| Item | Value |")
        self.assertIn("| Fee (USD) |  |", md)
        self.assertIn("| x |  |", md)

    def test_overlap_ratio(self):
        self.assertAlmostEqual(overlap_ratio((0, 0, 10, 10), (0, 0, 10, 5)), 0.5)
        self.assertEqual(overlap_ratio((0, 0, 1, 1), (5, 5, 6, 6)), 0.0)


class RetrievalTests(unittest.TestCase):
    def test_rrf_rewards_agreement(self):
        fused = rrf({"vector": ["a", "b", "c"], "graph": ["c", "d"]})
        order = [i for i, _ in fused]
        self.assertEqual(order[0], "c")
        self.assertLess(order.index("c"), order.index("d"))
        self.assertLess(order.index("a"), order.index("d"))

    def test_rrf_weights(self):
        fused = dict(rrf({"v": ["a"], "g": ["b"]}, weights={"v": 1.0, "g": 0.5}))
        self.assertGreater(fused["a"], fused["b"])


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.gs = GraphStore()
        self.gs.add_extraction("d:p1:c0", {
            "entities": [{"name": "Northwind Logistics LLC", "type": "org"}, {"name": "Halcyon Cloud Ltd", "type": "org"}],
            "relations": [{"head": "Northwind Logistics LLC", "relation": "contracts_with", "tail": "Halcyon Cloud Ltd"}],
        })
        self.gs.add_extraction("d:p2:c0", {
            "entities": [], "relations": [{"head": "Halcyon Cloud Ltd", "relation": "subsidiary_of", "tail": "Orion Holdings plc"}],
        })
        self.gs.add_extraction("d:p3:c0", {"entities": [{"name": "Orion Holdings plc"}], "relations": []})

    def test_multi_hop_expansion_reaches_bridge_chunks(self):
        seeds = self.gs.link_entities("What does Northwind Logistics LLC owe?")
        self.assertEqual(seeds, {"northwind logistics llc"})
        hits = dict(self.gs.expand(seeds, hops=2))
        self.assertEqual(hits["d:p1:c0"], 1.0)
        self.assertIn("d:p2:c0", hits)
        self.assertIn("d:p3:c0", hits)  # two hops away
        self.assertNotIn("d:p3:c0", dict(self.gs.expand(seeds, hops=1)))

    def test_entities_of_chunks_and_bad_input(self):
        self.assertIn("halcyon cloud ltd", self.gs.entities_of_chunks(["d:p2:c0"]))
        self.gs.add_extraction("x", "not a dict")
        self.gs.add_extraction("x", {"entities": [None, {"name": ""}], "relations": [{"head": "a"}]})

    def test_save_load_roundtrip(self):
        import tempfile, pathlib
        p = pathlib.Path(tempfile.mkdtemp()) / "g.json"
        self.gs.path = p
        self.gs.save()
        g2 = GraphStore.load(p)
        self.assertEqual(g2.size(), self.gs.size())
        self.assertEqual(dict(g2.expand({"northwind logistics llc"}, 2)), dict(self.gs.expand({"northwind logistics llc"}, 2)))

    def test_norm(self):
        self.assertEqual(norm('  "Halcyon  Cloud Ltd." '), "halcyon cloud ltd")


class AnswerTests(unittest.TestCase):
    def test_parse_citations_ignores_invalid_and_dedupes(self):
        ch = lambda i: Retrieved(Chunk(f"d:p{i}:c0", "d", i, f"text {i}", "text", [[0, 0, 1, 1]]), 0.1, ["vector"])
        cits = parse_citations("Fee is 5 [2]. Notice 60 [1][2][9].", [ch(1), ch(2)])
        self.assertEqual([c.marker for c in cits], [2, 1])
        self.assertEqual(cits[0].page, 2)

    def test_not_found_has_no_citations(self):
        self.assertEqual(parse_citations(NOT_FOUND, []), [])


class FakeLLM:
    def complete_json(self, system, user, **kw):
        if "atomic" in system:
            return {"claims": ["Fee is 18,500", "SLA is 99.9%"]}
        return {"verdicts": [{"claim": "a", "supported": True}, {"claim": "b", "supported": False}]}


class FaithfulnessTests(unittest.TestCase):
    def test_score(self):
        r = faithfulness("Fee is 18,500 [1]. SLA 99.9% [1].", ["ctx"], FakeLLM())
        self.assertEqual((r["claims"], r["supported"], r["score"]), (2, 1, 0.5))

    def test_no_claims(self):
        class Empty:
            def complete_json(self, *a, **k):
                return {"claims": []}
        self.assertIsNone(faithfulness("not found", ["c"], Empty())["score"])


class JsonTests(unittest.TestCase):
    def test_parse_json_variants(self):
        self.assertEqual(parse_json('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(parse_json('<think>hmm</think>{"a": 2}'), {"a": 2})
        with self.assertRaises(ValueError):
            parse_json("no json here")


if __name__ == "__main__":
    unittest.main()
