from datasets import load_from_disk
from bisect import bisect_right
from torch.utils.data import Dataset
from PIL import Image

class SegmentDataset(Dataset):
    def __init__(self, dataset):
        super().__init__()
        self.dataset = dataset
        num_segs = [len(item) for item in dataset['abc']]
        self.acc_num_segs = [sum(num_segs[:i+1], start=0) for i in range(len(num_segs))]

    def __len__(self):
        return self.acc_num_segs[-1]

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            # Handle slice notation
            start = idx.start if idx.start is not None else 0
            stop = idx.stop if idx.stop is not None else len(self)
            step = idx.step if idx.step is not None else 1
            indices = range(start, stop, step)
            return [self[i] for i in indices]
        
        # Handle integer index
        seg_idx = bisect_right(self.acc_num_segs, idx)
        inner_idx = idx - self.acc_num_segs[seg_idx-1] if seg_idx > 0 else idx
        abc_lines = self.dataset[seg_idx]['abc']
        prefix = ''
        for abc_line in abc_lines[:inner_idx]:
            prefix += abc_line 
        image_path = self.dataset[seg_idx]['image_paths'][inner_idx]
        image_path = '/'.join(image_path.split('/')[:-2] + image_path.split('/')[-1:])
        image = Image.open(image_path)
        target = abc_lines[inner_idx]
        return {
            'prefix': prefix,
            'image': image,
            'target': target,
        }

def get_segment_datasets(dataset_path):
    dataset = load_from_disk(dataset_path)
    train_dataset = SegmentDataset(dataset['train'])
    val_dataset = SegmentDataset(dataset['val'])
    test_dataset = SegmentDataset(dataset['test'])
    return train_dataset, val_dataset, test_dataset
