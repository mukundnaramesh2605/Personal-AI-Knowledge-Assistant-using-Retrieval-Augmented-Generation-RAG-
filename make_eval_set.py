"""
Builds tests/eval_set.json: the labelled set used by eval_rag.py.

Each item has the question, a hand-written expected answer, and the source chunk
that contains the answer (full chunk text, copied from the real index so it stays
honest). `evidence` is the exact line inside that chunk that holds the answer. The
retrieval check looks for the evidence text, so it still works if chunk size changes.

Questions come from tests/golden_questions.json and tests/boundary_questions.json
(answerable ones only; the one follow-up question is left out because it needs chat history).

Usage:  python make_eval_set.py      # rewrites tests/eval_set.json and checks every label
"""

import json
import os

import golden_test as g

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "tests", "eval_set.json")

# question id -> (chunk index(es) in the 15-chunk index, expected answer, evidence line)
LABELS = {
    "1": ([0], "24 days of paid annual leave per year.", "24 days of paid annual leave"),
    "2": ([3], "The maximum payload is 1500 kg.", "Maximum payload: 1500 kg"),
    "3": ([9], "Total revenue in Q3 2026 was 4.2 crore INR.", "Total revenue in Q3 2026 was 4.2 crore INR"),
    "4": ([6], "The unit price of a Battery Pack 48V is 55000 INR.", "P-103,Battery Pack 48V,30,55000,VoltCore"),
    "5": ([14], "The Hauler X2 has a 36 month warranty.", "Hauler X2,36,Premium"),
    "6": ([1], "Sana Khan is based in Hyderabad.", "E-05,Sana Khan,Support,Hyderabad,2023"),
    "7": ([13], "Ticket T-901 has been open for 5 days.", "T-901,LiDAR calibration drift,Medium,Open,5"),
    "8": ([11], "A restocking fee of 15 percent applies after 30 days.", "After 30 days, a restocking fee of 15 percent applies"),
    "9": ([2], "Standard delivery takes 6 to 8 weeks from order confirmation.", "Standard delivery of a Hauler X2 takes 6 to 8 weeks"),
    "10": ([5], "The Coimbatore headquarters has 140 staff.", "The Coimbatore headquarters has a staff of 140 people."),
    "11": ([12], "The current firmware version is v3.4.1.", "v3.4.1"),
    "12": ([4], "The Hauler X2 Mini launches on 1 March 2027.", "The Hauler X2 Mini will launch on 1 March 2027."),
    "13": ([7], "The Business plan costs 180000 INR per month.", '"monthly_fee_inr": 180000'),
    "14": ([6], "SenseTech supplies both the LiDAR Sensor and the Safety Camera.", "P-105,Safety Camera,80,9500,SenseTech"),
    "15": ([14], "The Hauler X2 comes with the Premium support tier.", "Hauler X2,36,Premium"),
    "16": ([4, 14], "The Hauler X2 Mini has a 24 month warranty (launching 1 March 2027).", "Hauler X2 Mini,24,Standard"),
    "17": ([0], "Up to 2 days of remote work per week, with core hours 11 AM to 4 PM IST.", "Employees may work remotely up to 2 days per week."),
    "18": ([7], "Starter is 45000 INR per month and Enterprise is 600000 INR per month.", '"monthly_fee_inr": 45000'),
    "19": ([3], "Battery life is 8 hours on a single charge.", "Battery life: 8 hours on a single charge"),
    "B1": ([0], "Northwind Robotics was founded in 2018.", "was founded in 2018 in Coimbatore"),
    "B2": ([3], "A full charge takes 90 minutes.", "Charging time: 90 minutes"),
    "B3": ([3], "It stops when an obstacle is within 1.2 meters.", "within 1.2 meters"),
    "B4": ([2], "India and the UAE.", "We currently ship within India and to the UAE."),
    "B5": ([9], "38 Hauler X2 units were sold in Q3.", "We sold 38 Hauler X2 units this quarter"),
    "B6": ([9], "BlueCart Logistics was the biggest client.", "Our biggest client was BlueCart Logistics"),
    "B7": ([0], "Up to 10 unused days can be carried forward.", "Unused leave up to 10 days can be carried"),
    "B8": ([7], "The free trial is 14 days.", '"free_trial_days": 14'),
    "B9": ([4], "The launch marketing budget is 25 lakh INR.", "Marketing budget for the launch is set at 25 lakh INR."),
    "B10": ([5], "The R&D lab is in Bangalore, Karnataka.", "R&D lab: Bangalore, Karnataka (opened 2022)"),
    "B11": ([5], "The Mumbai sales office opened in 2021.", "Sales office: Mumbai, Maharashtra (opened 2021)"),
    "B12": ([1], "Priya Nair works in HR.", "E-03,Priya Nair,HR,Coimbatore,2020"),
    "B13": ([4], "The Hauler X2 Mini will cost 12 lakh INR.", "The price of the Hauler X2 Mini will be 12 lakh INR."),
    "B14": ([12], "The first mapping run should take about 15 minutes.", "15 minutes"),
    "B15": ([9], "The customer satisfaction score was 92 percent.", "Customer satisfaction score reached 92 percent"),
    "B16": ([11], "Within 30 days of delivery.", "full refund within 30 days of delivery"),
    "B17": ([14], "The Charging Dock has the Basic support tier.", "Charging Dock,12,Basic"),
    "B18": ([1], "Sana Khan is in Hyderabad.", "E-05,Sana Khan,Support,Hyderabad,2023"),
    "B19": ([12], "The firmware version is v3.4.1.", "v3.4.1"),
    "B20": ([3], "The Hauler X2 maximum payload is 1500 kg.", "Maximum payload: 1500 kg"),
    "B21": ([0], "Employees get 24 days of paid annual leave per year.", "24 days of paid annual leave"),
    "B22": ([7], "The Enterprise plan includes 20 robots.", '"robots_included": 20'),
}


def main():
    store, _, _ = g.build_store(g.DOCS_DIR)
    questions = []
    for name in ("golden_questions.json", "boundary_questions.json"):
        with open(os.path.join(ROOT, "tests", name), encoding="utf-8") as f:
            questions += json.load(f)

    items = []
    for q in questions:
        key = str(q["id"])
        if q["expect_refusal"] or q.get("follow_up_of"):
            continue
        chunk_ids, answer, evidence = LABELS[key]
        chunks = [store.chunks[i] for i in chunk_ids]
        # every label must be real: the evidence is inside one of the chunks
        assert any(evidence in c["text"] for c in chunks), f"{key}: evidence not found in chunks {chunk_ids}"
        items.append({
            "id": key,
            "question": q["question"],
            "expected_answer": answer,
            "keywords": q["keywords"],
            "evidence": evidence,
            "source_file": chunks[0]["metadata"]["source"],
            "source_chunks": [{"source": c["metadata"]["source"], "text": c["text"]} for c in chunks],
        })

    missing = set(LABELS) - {i["id"] for i in items}
    assert not missing, f"labels for unknown or skipped questions: {missing}"
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)
    print(f"Wrote {len(items)} labelled questions to {OUT}")


if __name__ == "__main__":
    main()
