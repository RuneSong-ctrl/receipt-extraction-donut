import glob
import json
import os
import re
from collections import Counter

from zss import Node, simple_distance

LABELS = ["nm", "cnt", "price", "total_price"]
CM_LABELS = LABELS + ["none"]
ITEM_KEYS = ("nm", "cnt", "price")
TASK_TOKENS = {"4label": "<s_cord4>", "full": "<s_cordfull>"}


def _as_list(x):
    if x is None:
        return []
    return x if isinstance(x, list) else [x]


def _as_text(value):
    # CORD occasionally stores a field as a list of strings (multi-line names)
    if isinstance(value, list):
        return " ".join(_as_text(v) for v in value)
    return str(value)


def to_4label(tree):
    if not isinstance(tree, dict):
        return {}
    out = {}
    items = []
    for item in _as_list(tree.get("menu")):
        if isinstance(item, dict):
            kept = {k: _as_text(item[k]) for k in ITEM_KEYS if item.get(k) is not None}
            if kept:
                items.append(kept)
    if items:
        out["menu"] = items
    total = tree.get("total")
    if isinstance(total, dict) and total.get("total_price") is not None:
        out["total"] = {"total_price": _as_text(total["total_price"])}
    return out


def normalize_value(label, value):
    text = _as_text(value)
    if label in ("price", "total_price"):
        return re.sub(r"\D", "", text)
    if label == "cnt":
        # ponytail: first integer only, "1.5" becomes "1"; fractional qty is rare on receipts
        match = re.search(r"\d+", text)
        return match.group() if match else ""
    return " ".join(text.lower().split())


def norm4(tree):
    t = to_4label(tree)
    out = {}
    items = []
    for item in t.get("menu", []):
        normed = {k: normalize_value(k, v) for k, v in item.items()}
        normed = {k: v for k, v in normed.items() if v}
        if normed:
            items.append(normed)
    if items:
        out["menu"] = items
    total = normalize_value("total_price", t["total"]["total_price"]) if "total" in t else ""
    if total:
        out["total"] = {"total_price": total}
    return out


def json2token(obj):
    if isinstance(obj, dict):
        return "".join(f"<s_{k}>{json2token(v)}</s_{k}>" for k, v in obj.items())
    if isinstance(obj, list):
        return "<sep/>".join(json2token(v) for v in obj)
    return str(obj)


def is_parsed(tree):
    return isinstance(tree, dict) and bool(tree) and "text_sequence" not in tree


def collect_tokens(seqs):
    return sorted(set(re.findall(r"</?s_[^>]+>", "".join(seqs)))) + ["<sep/>"]


def field_pairs(tree):
    t = norm4(tree)
    pairs = Counter((k, v) for item in t.get("menu", []) for k, v in item.items())
    if "total" in t:
        pairs[("total_price", t["total"]["total_price"])] += 1
    return pairs


def field_prf(preds, gts):
    tp, fp, fn = Counter(), Counter(), Counter()
    for pred, gt in zip(preds, gts):
        p, g = field_pairs(pred), field_pairs(gt)
        for (k, _), n in (p & g).items():
            tp[k] += n
        for (k, _), n in (p - g).items():
            fp[k] += n
        for (k, _), n in (g - p).items():
            fn[k] += n
    out = {}
    for k in LABELS:
        precision = tp[k] / (tp[k] + fp[k]) if tp[k] + fp[k] else 0.0
        recall = tp[k] / (tp[k] + fn[k]) if tp[k] + fn[k] else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out[k] = {"precision": precision, "recall": recall, "f1": f1}
    out["macro_f1"] = sum(out[k]["f1"] for k in LABELS) / len(LABELS)
    return out


def _zss_tree(obj, label="<root>"):
    node = Node(label)
    if isinstance(obj, dict):
        for k, v in obj.items():
            node.addkid(_zss_tree(v, k))
    elif isinstance(obj, list):
        for v in obj:
            node.addkid(_zss_tree(v, "<item>"))
    else:
        node.addkid(Node(str(obj)))
    return node


def ted_accuracy(pred, gt):
    gt_tree = _zss_tree(norm4(gt))
    pred_norm = norm4(pred)
    denom = simple_distance(Node("<root>"), gt_tree)
    if denom == 0:
        return 1.0 if not pred_norm else 0.0
    return max(0.0, 1 - simple_distance(_zss_tree(pred_norm), gt_tree) / denom)


def confusion_5x5(preds, gts):
    idx = {k: i for i, k in enumerate(CM_LABELS)}
    cm = [[0] * len(CM_LABELS) for _ in CM_LABELS]
    for pred, gt in zip(preds, gts):
        p, g = field_pairs(pred), field_pairs(gt)
        same = p & g
        for (k, _), n in same.items():
            cm[idx[k]][idx[k]] += n
        p, g = p - same, g - same
        # same value, different label -> label confusion
        for gk, value in list(g):
            for pk, pv in list(p):
                if pv != value or pk == gk:
                    continue
                n = min(g[(gk, value)], p[(pk, pv)])
                if n <= 0:
                    continue
                cm[idx[gk]][idx[pk]] += n
                g[(gk, value)] -= n
                p[(pk, pv)] -= n
        for (k, _), n in (+g).items():
            cm[idx[k]][idx["none"]] += n  # missed
        for (k, _), n in (+p).items():
            cm[idx["none"]][idx[k]] += n  # hallucinated
    return cm


SPLIT_COLS = ["image", "gt_full", "gt_4label", "source"]


def load_splits(cord_data_dir, personal_dir):
    from datasets import Dataset, DatasetDict, Image, concatenate_datasets, load_dataset

    files = {
        s: sorted(glob.glob(os.path.join(cord_data_dir, f"{s}-*.parquet")))
        for s in ("train", "validation", "test")
    }
    cord = load_dataset("parquet", data_files=files).cast_column("image", Image())

    def from_cord(ds):
        gts = [json.loads(x)["gt_parse"] for x in ds["ground_truth"]]
        ds = ds.remove_columns("ground_truth")
        ds = ds.add_column("gt_full", [json.dumps(g, ensure_ascii=False) for g in gts])
        ds = ds.add_column("gt_4label", [json.dumps(to_4label(g), ensure_ascii=False) for g in gts])
        ds = ds.add_column("source", ["cord"] * len(gts))
        return ds.select_columns(SPLIT_COLS)

    def from_personal(split):
        rows = {c: [] for c in SPLIT_COLS}
        for path in sorted(glob.glob(os.path.join(personal_dir, split, "*.json"))):
            stem = os.path.splitext(path)[0]
            images = [p for p in glob.glob(glob.escape(stem) + ".*") if not p.endswith(".json")]
            if len(images) != 1:
                raise FileNotFoundError(f"need exactly 1 image for {path}, found {images}")
            with open(path, encoding="utf-8") as f:
                gt = json.load(f)["gt_parse"]
            rows["image"].append(images[0])
            rows["gt_full"].append(json.dumps(gt, ensure_ascii=False))
            rows["gt_4label"].append(json.dumps(to_4label(gt), ensure_ascii=False))
            rows["source"].append("personal")
        if not rows["image"]:
            return None
        return Dataset.from_dict(rows).cast_column("image", Image())

    train = from_cord(cord["train"])
    personal_train = from_personal("train")
    if personal_train is not None:
        train = concatenate_datasets([train, personal_train.cast(train.features)])
    out = DatasetDict({
        "train": train,
        "val": from_cord(cord["validation"]),
        "test": from_cord(cord["test"]),
    })
    test_real = from_personal("test")
    if test_real is not None:
        out["test_real"] = test_real.cast(train.features)
    return out


def check_sums(gt):
    # labeling aid: arithmetic every receipt should satisfy; returns the mismatches as readable strings
    def num(label, value):
        digits = normalize_value(label, value)
        return int(digits) if digits else None

    msgs, prices = [], []
    for item in _as_list(gt.get("menu")):
        qty, unit, price = num("cnt", item.get("cnt")), num("price", item.get("unitprice")), num("price", item.get("price"))
        if None not in (qty, unit, price) and qty * unit != price:
            msgs.append(f"{item.get('nm')}: {qty} x {unit} != {price}")
        prices.append(price)
    lines = sum(prices) if prices and None not in prices else None
    sub = {k: num("price", v) for k, v in (gt.get("sub_total") or {}).items()}
    base = sub.get("subtotal_price", lines)
    if lines is not None and base != lines:
        msgs.append(f"sum of lines {lines} != subtotal {base}")
    total = num("total_price", (gt.get("total") or {}).get("total_price"))
    if total is not None and base is not None:
        extra = sum(sub.get(k) or 0 for k in ("service_price", "tax_price", "othersvc_price")) - abs(sub.get("discount_price") or 0)
        if base + extra != total:
            msgs.append(f"subtotal {base} + fees {extra} != total {total}")
    return msgs


def load_val_dir(path):
    # labeled val set: <path>/val/{metadata_4label,metadata_full}.jsonl with rows {"file_name", "ground_truth": '{"gt_parse": ...}'}
    # returns None while the folder has no annotations yet
    from datasets import Dataset, Image

    val = os.path.join(path, "val")

    def read(kind):
        file = os.path.join(val, f"metadata_{kind}.jsonl")
        if not os.path.exists(file):
            return None
        with open(file, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        return {r["file_name"]: json.loads(r["ground_truth"])["gt_parse"] for r in rows}

    four, full = read("4label"), read("full")
    if not four or not full:
        return None
    assert four.keys() == full.keys(), (path, "metadata_4label and metadata_full list different files")
    names = sorted(four)
    return Dataset.from_dict({
        "image": [os.path.join(val, n) for n in names],
        "gt_full": [json.dumps(full[n], ensure_ascii=False) for n in names],
        "gt_4label": [json.dumps(to_4label(four[n]), ensure_ascii=False) for n in names],
        "source": [os.path.basename(path)] * len(names),
    }).cast_column("image", Image())


def target_max_length(tokenizer, seqs):
    # p99 of target length (+1 eos), rounded up to a multiple of 64
    lengths = sorted(len(tokenizer(s, add_special_tokens=False).input_ids) + 1 for s in seqs)
    p99 = lengths[min(len(lengths) - 1, int(0.99 * len(lengths)))]
    return -(-p99 // 64) * 64


def trained_max_length(generation_config):
    # transformers 5 keeps max_length only in generation_config.json; if unset, generate() silently stops at 20 tokens
    if not generation_config.max_length:
        raise ValueError("generation_config has no max_length: set model.generation_config.max_length = MAX_LEN before saving")
    return generation_config.max_length


def run_donut(model, processor, image, task_prompt, max_new_tokens):
    import torch
    from PIL import ImageOps

    tok = processor.tokenizer
    param = next(model.parameters())
    # datasets' Image feature already applies EXIF orientation; do the same for every other caller (API uploads)
    image = ImageOps.exif_transpose(image).convert("RGB")
    pixel_values = processor(images=image, return_tensors="pt").pixel_values
    pixel_values = pixel_values.to(param.device, param.dtype)
    prompt_ids = tok(task_prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(param.device)
    with torch.no_grad():
        out = model.generate(
            pixel_values,
            decoder_input_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            num_beams=1,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
            bad_words_ids=[[tok.unk_token_id]],
            use_cache=True,
        )
    ids = out[0]
    n_tokens = int((ids != tok.pad_token_id).sum()) - prompt_ids.shape[1]
    seq = tok.decode(ids, skip_special_tokens=False)
    seq = seq.replace(tok.eos_token, "").replace(tok.pad_token, "")
    seq = re.sub(r"<.*?>", "", seq, count=1).strip()  # drop the task start token
    return seq, n_tokens


