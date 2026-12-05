import unittest
from dataclasses import asdict, replace

from wp01.acquire import sensor_info
from wp01.build import prepare_events
from wp01.lifecycle import assign_sources, matwi, nonastreda, stamp_ns
from wp01.splits import splits


def passes():
    records = []
    for run in (2, 4):
        for block in range(1, 5):
            rid = f"T1R{run}B{block}"
            records.append(
                dict(
                    tool="T1",
                    rid=rid,
                    run=run,
                    block=block,
                    duration_s=block,
                    label="dulled" if (run, block) == (4, 2) else "used",
                    image=rid + ".jpg",
                    image_hash=rid + ".jpeg",
                    force_usable=True,
                    hash="same" if run == 2 and block <= 2 else rid,
                    timing_method="fixture",
                )
            )
    return records


class LifecycleTests(unittest.TestCase):
    def test_independent_gap_copy_and_endpoint_arithmetic(self):
        # 1+2+3+4, four missing passes at 2.5, then 1+2.
        for clock, endpoint in (("non-gap-v1", 23), ("non-recorded-v1", 13)):
            result, ledger, _ = nonastreda(passes(), clock)
            events, targets, tail = result[0]
            self.assertEqual(tail["endpoint_s"], endpoint)
            self.assertEqual((events[0].tau_s, events[0].source_id), (1, None))
            self.assertEqual((events[1].tau_s, events[1].source_id), (1, "T1R2B1.jpg"))
            self.assertEqual((events[2].dt_s, events[2].source_id), (2, "T1R2B2"))
            self.assertEqual(targets[0].rul_s, endpoint - 1)
            self.assertFalse(targets[1].rul_valid)
            self.assertEqual((targets[-1].rul_s, targets[-1].rul_valid), (0, False))
            self.assertEqual(tail["endpoint_gap_s"], 2)
            self.assertEqual(tail["declaration_after_event_id"], "T1R4B2/end")
            self.assertEqual(tail["endpoint_event_id"], "T1R4B2/end/declaration")
            self.assertEqual(tail["final_prefix_event_id"], "T1R4B1/image")
            self.assertEqual(len([s for s in ledger if s["source"] == "fixture"]), 8)
            self.assertNotIn("T1R4B2/image", {e.event_id for e in events})

    def test_future_durations_do_not_change_gap_and_censoring_is_explicit(self):
        r = passes()
        for p in r:
            p["label"] = "used"
        r[-1]["duration_s"] = 10000
        result, ledger, _ = nonastreda(r, "non-gap-v1")
        self.assertEqual(
            [s["duration_s"] for s in ledger if "prior_count" in s], [2.5] * 4
        )
        self.assertEqual(result[0][2]["endpoint_kind"], "right_censored")
        self.assertTrue(all(t.rul_s is None for t in result[0][1]))

    def test_global_quarantine_and_metadata_exclusion(self):
        visible, details = assign_sources(
            [("A", 1, "a", "shared"), ("B", 2, "b", "shared"), ("A", 3, "c", "unique")]
        )
        self.assertEqual(visible, {"c"})
        self.assertEqual(details[0]["rule"], "quarantine_cross_tool")
        event = nonastreda(passes(), "non-gap-v1")[0][0][0][0]
        self.assertTrue(
            {"rul_s", "label", "endpoint_s", "wear"}.isdisjoint(asdict(event))
        )
        with self.assertRaises(ValueError):
            replace(event, dt_s=-1)
        with self.assertRaises(ValueError):
            prepare_events(
                {},
                dict(
                    dataset="matwi", clock_version="non-gap-v1", endpoint_rule="wrong"
                ),
            )

    def test_actual_time_ticks_and_rejection_of_interior_faults(self):
        def payload(ns):
            return "".join(
                f"0,0,1,2,3,2022-01-01 00:00:00.{n:09}\n" for n in ns
            ).encode()

        e = sensor_info(payload([0, 600001, 1200002]))
        self.assertEqual(e["end_ns"] - e["start_ns"], 1800003)
        for seq in ([0, 600001, 600001], [0, 600001, 1800003], [0, 600001, 500000]):
            with self.assertRaises(ValueError):
                sensor_info(payload(seq))

    def test_matwi_order_age_annotations_and_end_boundary(self):
        epoch = stamp_ns("2022-01-01T00:00:00")
        a, b, c = "Set1/sensordata/a", "Set1/sensordata/b", "Set1/images/c"

        def row(sensor="", photo="", second=0):
            return dict(
                Set="1",
                SensorFile=sensor,
                ImageFile=photo,
                ImageDateTime=f"2022-01-01T00:00:{second:02}",
                type="adhesion",
                wear="70",
            )

        objects = {
            a: dict(
                start_ns=epoch, end_ns=epoch + 3 * 10**9, hash="a", force_usable=True
            ),
            b: dict(
                start_ns=epoch + 9 * 10**9,
                end_ns=epoch + 11 * 10**9,
                hash="b",
                force_usable=True,
            ),
            c: dict(file_sha256="c"),
        }
        result, annotations, _ = matwi(
            [row(a, c, 3), row(photo=c, second=3), row(b)], objects
        )
        events, targets, tail = result[0]
        self.assertEqual(
            [(e.kind, e.tau_s, e.dt_s) for e in events],
            [("pass_end", 3, 3), ("inspection", 3, 0), ("pass_end", 5, 2)],
        )
        self.assertEqual(len(annotations), 3)
        self.assertEqual(annotations[1]["type"], "adhesion")
        self.assertIsNone(annotations[0]["insert_id"])
        self.assertEqual(targets[0].rul_s, 2)
        self.assertEqual(tail["target_kind"], "remaining_recorded_operation")
        objects[b]["start_ns"] = epoch + 10**9
        with self.assertRaises(ValueError):
            matwi([row(a), row(b)], objects)

    def test_split_permutation_and_nested_holdout(self):
        tools = [f"T{i}" for i in range(10)]
        f = splits("nonastreda", tools)
        self.assertEqual(f, splits("nonastreda", tools[::-1]))
        self.assertCountEqual([t for fold in f for t in fold["test"]], tools)
        for fold in f:
            self.assertEqual(len(fold["test"]), 2)
            self.assertCountEqual(
                [t for r in fold["inner"] for t in r["validation"]], fold["train"]
            )
            for r in fold["inner"]:
                self.assertEqual(set(r["train"]) & set(r["validation"]), set())
                self.assertEqual(
                    set(r["train"]) | set(r["validation"]),
                    set(tools) - set(fold["test"]),
                )


if __name__ == "__main__":
    unittest.main()
