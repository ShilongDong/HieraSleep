"""独立核对 EDF78 的波形、原始标注与所有受试者划分。"""
import sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
import mne

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_loader.records import read_record, subject_from_name
from data_loader.splits import make_split, data_fingerprints
from preprocessing.sleep_edf import find_pairs
from utils.config import read_config, save_json


def verify_splits(cfg, files, fingerprints):
    """按训练配置检查所有折，确保受试者隔离及测试覆盖完整。"""
    tested, folds = [], []
    with patch("data_loader.splits.data_fingerprints", return_value=fingerprints):
        for fold in range(cfg["n_folds"]):
            split = make_split(cfg["data_dir"], fold, cfg["seed"], cfg["val_subjects"], cfg["n_folds"],
                               cfg["permutation_path"], "edf78")
            groups = [set(split["subjects"][key]) for key in ("train", "val", "test")]
            assert not (groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
            assert len(set.union(*groups)) == 78
            assert len(groups[1]) == cfg["val_subjects"]
            assigned = [path for key in ("train", "val", "test") for path in split[key]]
            assert len(assigned) == len(set(assigned)) == len(files)
            tested.extend(split["subjects"]["test"])
            folds.append({"fold":fold, "subjects":split["subjects"],
                          "record_counts":{key:len(split[key]) for key in ("train", "val", "test")}})
    assert len(tested) == len(set(tested)) == 78
    return folds


def main():
    cfg = read_config(ROOT / "configs/edf78_teacher.json")
    pairs = find_pairs(ROOT.parent / "sleep-edf-database-expanded-1.0.0/sleep-cassette", "edf78")
    stages = {"Sleep stage W":0, "Sleep stage 1":1, "Sleep stage 2":2,
              "Sleep stage 3":3, "Sleep stage 4":3, "Sleep stage R":4}
    counts = np.zeros(5, dtype=np.int64)
    records = []
    for number, (psg, hyp) in enumerate(pairs, 1):
        path = Path(cfg["data_dir"]) / psg.name.replace("-PSG.edf", ".npz")
        eeg, eog, y, idx = read_record(path)
        with np.load(path, allow_pickle=False) as z:
            assert str(z["signal_unit"].item()) == "uV"
            assert subject_from_name(path) == subject_from_name(psg.name)
        raw = mne.io.read_raw_edf(psg, include=["EEG Fpz-Cz", "EOG horizontal"], preload=False, verbose="ERROR")
        try:
            raw.reorder_channels(["EEG Fpz-Cz", "EOG horizontal"])
            raw.set_annotations(mne.read_annotations(hyp), verbose="ERROR")
            events, _ = mne.events_from_annotations(raw, event_id=stages, chunk_duration=30., verbose="ERROR")
            assert np.all(events[:, 0] % 3000 == 0), psg.name
            event_idx = events[:, 0] // 3000
            inside = event_idx < raw.n_times // 3000
            event_idx, labels = event_idx[inside], events[inside, 2]
            asleep = event_idx[labels != 0]
            select = (event_idx >= max(0, int(asleep[0])-60)) & (event_idx <= int(asleep[-1])+60)
            np.testing.assert_array_equal(idx, event_idx[select], err_msg=psg.name)
            np.testing.assert_array_equal(y, labels[select], err_msg=psg.name)
            # 每晚抽取首、中、末三个片段，直接从原始 EDF 核对双通道波形。
            for i in sorted({0, len(idx)//2, len(idx)-1}):
                sample = raw.get_data(start=int(idx[i])*3000, stop=(int(idx[i])+1)*3000) * 1e6
                np.testing.assert_allclose(eeg[i, 0], sample[0].astype(np.float32), rtol=1e-6, atol=1e-5)
                np.testing.assert_allclose(eog[i, 0], sample[1].astype(np.float32), rtol=1e-6, atol=1e-5)
        finally:
            raw.close()
        counts += np.bincount(y, minlength=5)
        records.append({"file":path.name, "epochs":len(y), "labels_match_raw":True, "waveform_samples_checked":3})
        print(f"verified {number}/{len(pairs)}: {path.name}", flush=True)
    files = sorted(Path(cfg["data_dir"]).glob("SC*.npz"))
    fingerprints = data_fingerprints(files)
    folds = verify_splits(cfg, files, fingerprints)
    report = {"dataset":"edf78", "status":"passed", "subjects":78, "records":153,
              "epochs":int(counts.sum()), "class_counts":counts.tolist(), "folds_checked":cfg["n_folds"],
              "all_labels_checked_against_raw":True, "waveform_samples_checked":153*3,
              "data_sha256":fingerprints, "records_verified":records, "folds":folds}
    output = ROOT / "outputs/edf78/preprocessing_validation.json"
    save_json(output, report)
    print(f"PASSED: {report['epochs']} epochs; report: {output}", flush=True)


if __name__ == "__main__":
    main()
