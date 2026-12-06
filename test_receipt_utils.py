import json
import os
import tempfile

from receipt_utils import (
    CM_LABELS,
    check_sums,
    collect_tokens,
    confusion_5x5,
    field_prf,
    is_parsed,
    json2token,
    load_val_dir,
    norm4,
    normalize_value,
    ted_accuracy,
    to_4label,
)

FULL = {
    "menu": [
        {
            "nm": "Ice Tea",
            "cnt": "1 x",
            "price": "24,000",
            "unitprice": "24,000",
            "sub": {"nm": "Less Sugar", "price": "0"},
        },
        {"nm": ["-", "Gyro Platter"], "cnt": "2", "price": "120.000"},
    ],
    "sub_total": {"subtotal_price": "144,000", "tax_price": "14,400"},
    "total": {"total_price": "158.400", "cashprice": "200.000"},
}


def test_to_4label_list_menu():
    assert to_4label(FULL) == {
        "menu": [
            {"nm": "Ice Tea", "cnt": "1 x", "price": "24,000"},
            {"nm": "- Gyro Platter", "cnt": "2", "price": "120.000"},
        ],
        "total": {"total_price": "158.400"},
    }


def test_to_4label_dict_menu_and_missing_total():
    gt = {"menu": {"nm": "Nasi", "price": "10.000", "num": "7"}, "total": None}
    assert to_4label(gt) == {"menu": [{"nm": "Nasi", "price": "10.000"}]}


def test_to_4label_drops_empty_items_and_bad_input():
    assert to_4label({"menu": [{"unitprice": "5"}]}) == {}
    assert to_4label({"menu": [{"nm": None, "cnt": "1"}], "total": {"total_price": None}}) == {
        "menu": [{"cnt": "1"}]
    }
    assert to_4label({"text_sequence": "garbage"}) == {}
    assert to_4label("not a dict") == {}


def test_to_4label_is_idempotent():
    once = to_4label(FULL)
    assert to_4label(once) == once


def test_normalize_value():
    assert normalize_value("price", "24,000") == "24000"
    assert normalize_value("total_price", "Rp 158.400") == "158400"
    assert normalize_value("cnt", "1 x") == "1"
    assert normalize_value("cnt", "x") == ""
    assert normalize_value("nm", "  Ice   TEA ") == "ice tea"
    assert normalize_value("nm", ["-", "Gyro"]) == "- gyro"


def test_norm4():
    assert norm4(FULL) == {
        "menu": [
            {"nm": "ice tea", "cnt": "1", "price": "24000"},
            {"nm": "- gyro platter", "cnt": "2", "price": "120000"},
        ],
        "total": {"total_price": "158400"},
    }


def test_json2token():
    tree = {"menu": [{"nm": "A", "cnt": "1"}, {"nm": "B"}], "total": {"total_price": "9"}}
    assert json2token(tree) == (
        "<s_menu><s_nm>A</s_nm><s_cnt>1</s_cnt><sep/><s_nm>B</s_nm></s_menu>"
        "<s_total><s_total_price>9</s_total_price></s_total>"
    )


def test_is_parsed():
    # processor.token2json returns {"text_sequence": ...} when nothing parses
    assert is_parsed({"menu": []})
    assert not is_parsed({})
    assert not is_parsed({"text_sequence": "x"})


def test_collect_tokens():
    toks = collect_tokens([json2token(to_4label(FULL))])
    assert toks[-1] == "<sep/>"
    assert set(toks) == {
        "<s_menu>", "</s_menu>", "<s_nm>", "</s_nm>", "<s_cnt>", "</s_cnt>",
        "<s_price>", "</s_price>", "<s_total>", "</s_total>",
        "<s_total_price>", "</s_total_price>", "<sep/>",
    }


GT = {"menu": [{"nm": "Ice Tea", "cnt": "1 x", "price": "24,000"}], "total": {"total_price": "24.000"}}
PRED = {"menu": {"nm": "ice tea", "cnt": "1", "price": "25000"}, "total": {"total_price": "24000"}}
IDX = {k: i for i, k in enumerate(CM_LABELS)}


def test_field_prf_hand_computed():
    r = field_prf([PRED], [GT])
    assert r["nm"]["f1"] == 1.0
    assert r["cnt"]["f1"] == 1.0
    assert r["total_price"]["f1"] == 1.0
    assert r["price"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    assert r["macro_f1"] == 0.75


def test_field_prf_counts_duplicates():
    gt = {"menu": [{"cnt": "1"}, {"cnt": "1"}]}
    pred = {"menu": [{"cnt": "1"}]}
    r = field_prf([pred], [gt])
    assert r["cnt"]["precision"] == 1.0
    assert r["cnt"]["recall"] == 0.5


def test_ted_accuracy():
    assert ted_accuracy(GT, GT) == 1.0
    assert ted_accuracy({}, GT) == 0.0
    assert ted_accuracy({"text_sequence": "x"}, GT) == 0.0
    # 11 non-root nodes in GT, one leaf differs -> 1 - 1/11
    assert abs(ted_accuracy(PRED, GT) - (1 - 1 / 11)) < 1e-9
    assert ted_accuracy({}, {}) == 1.0


def test_confusion_hand_computed():
    cm = confusion_5x5([PRED], [GT])
    assert cm[IDX["nm"]][IDX["nm"]] == 1
    assert cm[IDX["cnt"]][IDX["cnt"]] == 1
    assert cm[IDX["total_price"]][IDX["total_price"]] == 1
    assert cm[IDX["price"]][IDX["none"]] == 1  # GT price missed
    assert cm[IDX["none"]][IDX["price"]] == 1  # predicted price not in GT
    assert sum(map(sum, cm)) == 5


def test_confusion_label_swap():
    gt = {"menu": [{"price": "10"}], "total": {"total_price": "20"}}
    pred = {"menu": [{"price": "20"}]}
    cm = confusion_5x5([pred], [gt])
    assert cm[IDX["total_price"]][IDX["price"]] == 1
    assert cm[IDX["price"]][IDX["none"]] == 1
    assert sum(map(sum, cm)) == 2


def test_check_sums():
    shopee = {
        "menu": [{"nm": "Yoyo", "cnt": "56", "unitprice": "Rp2.001", "price": "Rp112.056"}],
        "sub_total": {"subtotal_price": "Rp112.056", "service_price": "Rp1.000", "discount_price": "-Rp30.000"},
        "total": {"total_price": "Rp83.056"},
    }
    assert check_sums(shopee) == []
    assert check_sums({"menu": [{"nm": "A", "price": "5.000"}], "total": {"total_price": "5.000"}}) == []
    assert check_sums({"menu": [{"nm": "A"}]}) == []  # nothing to compare
    bad = {"menu": [{"nm": "Bunga", "cnt": "2", "unitprice": "5.000", "price": "9.000"}], "total": {"total_price": "10.000"}}
    assert check_sums(bad) == ["Bunga: 2 x 5000 != 9000", "subtotal 9000 + fees 0 != total 10000"]


def test_load_val_dir():
    from PIL import Image

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
        assert load_val_dir(root) is None  # no val/ yet (unlabeled dataset folder)
        val = os.path.join(root, "val")
        os.makedirs(val)
        Image.new("RGB", (8, 8)).save(os.path.join(val, "a.jpg"))
        four = {"menu": [{"nm": "Ice Tea", "cnt": "1", "price": "24.000"}], "total": {"total_price": "Rp 24.000"}}
        for kind, gt in (("4label", four), ("full", {**four, "sub_total": {"tax_price": "1"}})):
            with open(os.path.join(val, f"metadata_{kind}.jsonl"), "w", encoding="utf-8") as f:
                f.write(json.dumps({"file_name": "a.jpg", "ground_truth": json.dumps({"gt_parse": gt})}) + "\n")
        ds = load_val_dir(root)
        assert len(ds) == 1 and ds[0]["image"].size == (8, 8)
        assert json.loads(ds[0]["gt_4label"]) == four
        assert "sub_total" in json.loads(ds[0]["gt_full"])
        assert ds[0]["source"] == os.path.basename(root)


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for t in tests:
        t()
    print(f"OK - {len(tests)} tests passed")
