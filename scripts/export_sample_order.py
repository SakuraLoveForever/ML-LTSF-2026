"""Export the test-sample order and variable names required by 02_Experiments/protocol.md.

protocol.md asks every key run to ship, next to pred.npy / true.npy / the
checkpoint:

  * the order of the test samples,
  * the variable names,
  * so that member 6 can restore the curves and locate failure windows.

pred.npy / true.npy are stored on the standardized scale, so the scaler
parameters are exported as well; without them the arrays cannot be mapped back
to physical units.

For every (dataset, seq_len, pred_len) this writes

    sample_order_<dataset>_sl<seq>_pl<pred>.csv
        one row per test sample: sample index, the timestamp of the first
        forecast step, the timestamp of the last forecast step

    variables_<dataset>.json
        channel names in array order, the target column, the scaler mean and
        standard deviation, the split boundaries and the sampling frequency

Usage:
    python scripts/export_sample_order.py --out-dir 02_Experiments/task5_gpu/sample_order
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_benchmark import DATA, HORIZONS, SEQ_LENS  # noqa: E402

TARGET = 'OT'


def borders(dataset, rows, seq_len):
    """Reproduce the split borders of data_provider/data_loader.py."""
    if dataset in ('ETTh1', 'ETTh2'):
        factor = 24
    elif dataset == 'ETTm1':
        factor = 24 * 4
    else:
        num_train = int(rows * 0.7)
        num_test = int(rows * 0.2)
        num_vali = rows - num_train - num_test
        return {
            'train': (0, num_train),
            'val': (num_train - seq_len, num_train + num_vali),
            'test': (rows - num_test - seq_len, rows),
        }
    border1s = [0,
                12 * 30 * factor - seq_len,
                12 * 30 * factor + 4 * 30 * factor - seq_len]
    border2s = [12 * 30 * factor,
                12 * 30 * factor + 4 * 30 * factor,
                12 * 30 * factor + 8 * 30 * factor]
    return {'train': (border1s[0], border2s[0]),
            'val': (border1s[1], border2s[1]),
            'test': (border1s[2], border2s[2])}


def read_csv(dataset):
    info = DATA[dataset]
    path = REPO / "dataset" / info["file"]
    frame = pd.read_csv(path)
    frame['date'] = pd.to_datetime(frame['date'])
    return frame


def scaler_params(frame, dataset, seq_len):
    info = DATA[dataset]
    values = frame[list(frame.columns[1:])].values
    border = borders(dataset, len(frame), seq_len)
    train = values[border['train'][0]:border['train'][1]]
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return mean.tolist(), std.tolist()


def export_dataset(dataset, out_dir, seq_lens, horizons):
    info = DATA[dataset]
    frame = read_csv(dataset)
    channels = list(frame.columns[1:])
    freq = info['freq']
    written = []

    for seq_len in seq_lens:
        border = borders(dataset, len(frame), seq_len)
        test_start, test_end = border['test']
        block = frame.iloc[test_start:test_end]
        stamps = block['date'].reset_index(drop=True)
        for pred_len in horizons:
            # The number of test samples depends on the horizon: the loader
            # yields len(block) - seq_len - pred_len + 1 windows, so one
            # shared count would shift the timestamps of every forecast
            # shorter than the longest horizon.
            count = len(block) - seq_len - pred_len + 1
            if count <= 0:
                continue
            rows = []
            for index in range(count):
                first = stamps.iloc[index + seq_len]
                last = stamps.iloc[index + seq_len + pred_len - 1]
                rows.append({
                    'sample_index': index,
                    'target_start': first.isoformat(),
                    'target_end': last.isoformat(),
                    'input_start': stamps.iloc[index].isoformat(),
                })
            path = out_dir / 'sample_order_{}_sl{}_pl{}.csv'.format(
                dataset, seq_len, pred_len)
            pd.DataFrame(rows).to_csv(path, index=False, lineterminator='\n')
            written.append(path.name)

        mean, std = scaler_params(frame, dataset, seq_len)
        meta = {
            'dataset': dataset,
            'file': info['file'],
            'loader': info['loader'],
            'rows': int(len(frame)),
            'sampling_freq': freq,
            'enc_in': info['enc_in'],
            'features': 'M',
            'variables': channels,
            'target': TARGET if TARGET in channels else channels[-1],
            'channel_count': len(channels),
            'split_borders_seq_len_{}'.format(seq_len): {
                name: [int(start), int(end)]
                for name, (start, end) in border.items()
            },
            'scaler': {
                'fit_on': 'train split only',
                'mean': mean,
                'std': std,
            },
            'array_layout': {
                'pred_npy': '[sample, pred_len, channel]',
                'true_npy': '[sample, pred_len, channel]',
                'scale': 'standardized; divide by std and add mean for physical units',
            },
        }
        meta_path = out_dir / 'variables_{}_sl{}.json'.format(dataset, seq_len)
        meta_path.write_text(json.dumps(meta, indent=2), encoding='utf-8')
        written.append(meta_path.name)
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", default=str(REPO / "02_Experiments" / "task5_gpu" / "sample_order"))
    parser.add_argument("--datasets", nargs="+", default=list(DATA))
    parser.add_argument("--seq-lens", nargs="+", type=int, default=[336])
    parser.add_argument("--horizons", nargs="+", type=int, default=list(HORIZONS))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets:
        names = export_dataset(dataset, out_dir, args.seq_lens, args.horizons)
        print('{}: {} files'.format(dataset, len(names)))
    print('written to', out_dir)
    return 0


if __name__ == '__main__':
    sys.exit(main())
