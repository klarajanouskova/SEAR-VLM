"""
ImageNet1k datasets class.

If split is:
'test': the official validation set is used for testing.
'test_v2': ImageNetV2, new test data for the ImageNet benchmark. https://imagenetv2.org/   https://huggingface.co/datasets/vaishaal/ImageNetV2
            - We use the 'MatchedFrequency' split, which is the most similar to the original ImageNet.
'test_a': ImageNet-A, an adversarial test dataset of 200 subclasses https://github.com/hendrycks/natural-adv-examples
'test_r': ImageNet-R(endition) a test set of 200 subclasses  https://github.com/hendrycks/imagenet-r
'test_object_net': ObjectNet, a test set - we take the 113 classes overlapping ImageNet  https://objectnet.dev/
                - Beware: some classes are merged together: e.g. 'Alarm clock' merges the 2 Imagenet classes 'analog clock; digital clock', so we return labels [409, 530]
                - Uncomment the line "if split=='test_object_net': img = crop_border(img)" if you have not removed the red border from the ObjectNet images.
'test_sketch': ImageNet-Sketch, all 1000 classes,  https://github.com/HaohanWang/ImageNet-Sketch
'test_counter_animal': CounterAnimal, 45 classes, https://counteranimal.github.io/ . It may be further split into:
            - 'test_c_an_common'  -- frequently appeared backgrounds
            - 'test_c_an_counter' -- less common but still plausible backgrounds
'test_hin': HardImageNet, 15 classes, https://github.com/mmoayeri/hardImageNet
'test_reimagenet': ReImageNet, the vrg-prague/ReImageNet multilabel reannotation of the official val set.
                - Labels are the per-image reannotated class indices (each image's set already lists
                  every synonym-group member, so no equivalence expansion is needed); an EMPTY list
                  marks a category-N image (no valid ImageNet label). Gated annotations, see download.py.

-'test_clean_A', 'test_cl_A_B' are the cleaned labels for the 'test' set, filtered as follows:
    The dataframe for the splits 'test_clean' and the following description is due to Nikita Kisel and Illia Volkov:
    The results for test/validation were collected from analyses conducted by other works. Columns:
    "id" -- the id of the image (in the pytorch version every image has name in the following format "ILSVRC2012_val_000{id}. JPEG", the number of zeros before the id may vary depending on the length of the number);
    "validation" -- "+" or "*", one for each work that validated this image, where "+" is a manual validation by any annotators, and "*" is a validation by some model or other machine-only validation;
    "original_label" is clear;
    "category" -- "A" if all works that looked at the image agreed that the original label is correct,
                "B" if all works agreed that the original label is incorrect and proposed the same new label,
                "M" if all works agreed that the image is a multi-label,
                "X" if works did not agree on the same conclusion,
                "Z" if works agreed that the image is ambiguous and no label can be provided;
    "proposed_labels" -- one new label in case of category "A" or "B", NaN in case of "Z" or "X", or "new_label_1, new_label_2 ..." in case of category "M".
"""
from pathlib import Path
import torchvision
import pandas as pd
import json
import yaml
from datasets.base_dataset import BaseDataset

_CATEGORIES_PATH = Path(__file__).parent.parent / "prompts" / "imagenet" / "categories.yaml"
_CLASS_TO_IDX_PATH = Path(__file__).parent / "class_to_idx.json"

IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp")


def check_reimagenet_label_order(wnids_in_order: list, *, source_path) -> None:
    """Raise if ReImageNet's label-index order doesn't match ours.

    ``wnids_in_order`` is the parsed contents of ReImageNet's
    ``label_names.json`` — the 1000 WordNet ids in the order its per-image
    (``test_reimagenet`` split) and per-box (``region_recognition`` box
    loader) label indices index into. Our class names (``categories.yaml``)
    and prompts assume ``class_to_idx.json``'s order; if the two ever
    diverge, every metric consuming those indices would be silently wrong.
    Every caller that trusts ReImageNet label indices must call this first.
    """
    with open(_CLASS_TO_IDX_PATH) as fh:
        class_to_idx = json.load(fh)
    ours = sorted(class_to_idx, key=class_to_idx.get)
    if wnids_in_order != ours:
        raise ValueError(
            f"ReImageNet label order in {source_path} does not match "
            "class_to_idx.json — class names/prompts would be misaligned."
        )


class ImageNet1k(BaseDataset):
    def __init__(self, *, reimagenet_annotations_dir=None, **base_kwargs):
        """
        Args:
            reimagenet_annotations_dir: where the gated ReImageNet annotation
                files live (``test_reimagenet`` split only). ``None`` means
                the dataset dir (``<root>/imagenet_pytorch/``); set it (config
                key ``data.reimagenet_annotations_dir``) when that mount is
                read-only, e.g. ``<path.data>/ReImageNet``. Annotation data
                lives with the data — never inside the repo tree.
            base_kwargs - see BaseDataset
        """
        self.reimagenet_annotations_dir = reimagenet_annotations_dir
        # Load clean class name mapping (id → name)
        with open(_CATEGORIES_PATH) as f:
            self.categories: dict[int, str] = yaml.safe_load(f)

        # Load class mappings
        self.script_dir = Path(__file__).parent
        with open(self.script_dir / "class_to_idx.json", "r") as f:
            self.class_to_idx = json.load(f)  # This is all 1000 original classes
        self.classes = sorted(self.class_to_idx.keys())
        self.n_classes = len(self.classes)  # This is 1000, even the present classes are fewer. This makes classification more challenging
        self.present_labels = self.class_to_idx.values() # All 1000 labels, it gets updated for certain splits later

        # Get dataset directories
        self.dataset_dir, self.folder_name_split = self._get_dataset_dirs(base_kwargs['split'])

        super().__init__(**base_kwargs)

    def _get_metadata(self, img_path, img_size, label):
        meta = super()._get_metadata(img_path, img_size, label)
        labels = label if isinstance(label, list) else [label]
        meta["class_name"] = " / ".join(self.categories.get(l, "?") for l in labels)
        return meta

    def _gather_samples(self):
        """ Gather image paths and labels based on split """
        if self.split == 'train':
            return self._get_train_images_paths_labels()
        if self.split == 'test_reimagenet':
            return self._get_reimagenet_paths_labels()
        if 'test' in self.split:
            return self._get_test_images_paths_labels()
        raise ValueError(f"Invalid split: {self.split}. Supported: train, test_reimagenet, and test* splits.")

    def _get_train_images_paths_labels(self):
        """Gather paths/labels from the standard ImageFolder train layout.

        Expects ``<root>/imagenet_pytorch/train/<wnid>/*.JPEG`` with WordNet
        IDs as folder names matching the keys of ``class_to_idx``.
        """
        train_dir = Path(self.root) / self.dataset_dir / self.folder_name_split
        return torchvision.datasets.folder.make_dataset(
            train_dir,
            class_to_idx=self.class_to_idx,
            extensions=IMG_EXTENSIONS,
        )

    def _get_test_images_paths_labels(self):
        folder_to_labels, present_labels = self._get_folder_to_labels()
        self.present_labels = present_labels # update present labels

        all_paths_and_labels = torchvision.datasets.folder.make_dataset(
            Path(self.root) / self.dataset_dir / self.folder_name_split,
            class_to_idx=folder_to_labels,
            extensions=IMG_EXTENSIONS
        )
        if self.split in ['test', 'test_a', 'test_r', 'test_object_net', 'test_sketch', 'test_counter_animal', 'test_hin', 'test_v2']:
            filtered_paths_and_labels = all_paths_and_labels
        elif self.split in ['test_c_an_common', 'test_c_an_counter']:
            sub_label = self.split.split('_')[-1]  # 'common' or 'counter'
            filtered_paths_and_labels = [p_l for p_l in all_paths_and_labels if sub_label in p_l[0].split('/')[-2]]
        elif self.split in ['test_clean_A', 'test_cl_A_B']: # the case of cleaned labels
            df = self._get_clean_labels_df()
            path_to_id = lambda p: int(Path(p).name.split('_')[-1].split('.')[0][3:])  # eg .../ILSVRC2012_val_00000293.JPEG -> 293
            if self.split == 'test_clean_A':
                filtered_paths_and_labels = get_filtered_paths_and_labels_A(df, all_paths_and_labels, path_to_id)
            elif self.split == 'test_cl_A_B':
                filtered_paths_and_labels = get_filtered_paths_and_labels_A_B(df, all_paths_and_labels, path_to_id)
        else:
            raise NotImplementedError(f"Split {self.split} not implemented yet")

        return filtered_paths_and_labels

    def _get_folder_to_labels(self):
        present_labels = None  # numeric labels; present_classes will be folder names
        present_classes, folder_to_temp_labels = torchvision.datasets.folder.find_classes(
            Path(self.root) / self.dataset_dir / self.folder_name_split)
        if self.split in ['test', 'test_clean_A', 'test_cl_A_B', 'test_sketch']:
            folder_to_labels = folder_to_temp_labels
            assert present_classes == self.classes and folder_to_labels == self.class_to_idx
        elif self.split in ['test_a', 'test_r']:
            folder_to_labels = {class_n: self.class_to_idx[class_n] for class_n in present_classes}
            assert len(folder_to_labels) == 200
        elif self.split == 'test_object_net':
            present_labels, _, folder_to_labels, _ = get_object_net_metadata(Path(self.root) / self.dataset_dir)
            assert len(folder_to_labels) == 113 and len(present_labels) == 125
        elif self.split == 'test_hin':
            present_labels = get_hin_labels()
            folder_to_labels = {folder: label for folder, label in folder_to_temp_labels.items() if label in present_labels}
            assert len(folder_to_labels) == 15
        elif self.split in ['test_counter_animal', 'test_c_an_common', 'test_c_an_counter']:
            folder_to_labels = {folder: int(folder.split(' ')[0]) for folder in present_classes}
            assert len(folder_to_labels) == 45
        elif self.split == 'test_v2':
            folder_to_labels = {j: int(j) for j in present_classes}
            assert len(folder_to_labels) == 1000
        else:
            raise ValueError(f"Invalid split: {self.split}")

        if present_labels is None:
            present_labels = list(folder_to_labels.values())

        return folder_to_labels, present_labels

    def _get_reimagenet_paths_labels(self):
        """Paths + multilabel label sets for the ReImageNet relabeled val.

        Reads ``reannotation.jsonl`` (the ``vrg-prague/ReImageNet`` reannotation
        of the ImageNet-1k val set) and pairs each row's image with its
        ``reannotated_labels`` (0-999 indices). These are the admissible labels
        directly: each image's reannotation **already lists every member of a
        synonym group** (``class_update_config.json``'s ``eq_classes``, e.g.
        ``laptop: [620, 681]``), so no equivalence expansion is needed — the
        label set is the ground truth the metrics score against. (Verified on
        the released file: of 3000 images touching a synonym group, all list
        every sibling.) The labels are also mirrored to
        ``extra_meta["reannotated_labels"]`` as the source-annotation record.

        ReImageNet uses ``-1`` as a "Not Sure" sentinel (not a class index).
        It is dropped here so it never reaches a multi-hot collate, where a
        negative index would silently wrap to class 999 and corrupt scores.
        A row left with no valid label is category N (empty set): no valid
        ImageNet label exists for the image.

        Two more fields are passed through verbatim from the raw row into
        ``extra_meta``:
            "bboxes" -- the row's GT box annotations (list of dicts with
                ``coordinates`` [x1, y1, x2, y2], ``labels``, ``crowd_flag``,
                ``dominant_object``, ...); coordinates are absolute pixels in
                the ORIGINAL image (compare against ``meta["image_size"]``,
                not any transformed/resized tensor). No schema transformation
                is applied here. Defaults to ``[]`` when the row has none.
            "original_class" -- the row's ``original_class`` list, coerced to
                sorted ``int``s. Defaults to ``[]`` when absent.
        """
        ann_path = self._find_reimagenet_file('reannotation.jsonl')
        self._verify_reimagenet_label_order()
        val_dir = Path(self.root) / self.dataset_dir / self.folder_name_split
        samples = []
        with open(ann_path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                labels = sorted({int(x) for x in row["reannotated_labels"] if int(x) >= 0})
                meta = {
                    "reannotated_labels": labels,
                    "bboxes": row.get("bboxes") or [],
                    "original_class": sorted(int(x) for x in row.get("original_class") or []),
                }
                samples.append((str(val_dir / row["file_path"]), labels, meta))
        if not samples:
            raise ValueError(f"ReImageNet reannotation file has no rows: {ann_path}")
        return samples

    def _verify_reimagenet_label_order(self):
        """Assert ReImageNet's class-index order matches our vocabulary.

        The file is required (``_find_reimagenet_file`` fails fast when it is
        absent); see :func:`check_reimagenet_label_order` for why the check
        matters and any mismatch raises.
        """
        path = self._find_reimagenet_file('label_names.json')
        with open(path) as fh:
            theirs = json.load(fh)
        check_reimagenet_label_order(theirs, source_path=path)

    def _reimagenet_dir(self):
        if self.reimagenet_annotations_dir:
            return Path(self.reimagenet_annotations_dir)
        return Path(self.root) / self.dataset_dir

    def _find_reimagenet_file(self, filename: str):
        """Locate a ReImageNet annotation file.

        Looks only in :meth:`_reimagenet_dir` (the dataset dir, or the
        explicit ``data.reimagenet_annotations_dir`` override) — annotation
        data lives with the data, never inside the repo tree. Fails fast
        naming the expected path and how to fetch it.
        """
        path = self._reimagenet_dir() / filename
        if not path.exists():
            raise FileNotFoundError(
                f"ReImageNet {filename} not found at {path}; download the "
                "annotations (see docs/datasets.md for the source), or "
                "point data.reimagenet_annotations_dir at them."
            )
        return path

    def _get_clean_labels_df(self):
        df_path = self.script_dir / 'combined_val_result.csv'
        if not df_path.exists():
            df_path = Path(self.root).parent / 'combined_val_result.csv'
            assert df_path.exists(), f"The cleaned labels test file not found: {df_path}"
        return pd.read_csv(df_path, index_col='id')

    @staticmethod
    def _get_dataset_dirs(split):
        assert split in ['train', 'test', 'test_a', 'test_r', 'test_object_net', 'test_sketch', 'test_hin', 'test_v2',
                         'test_counter_animal', 'test_c_an_common', 'test_c_an_counter', 'test_st_dogs',
                         'test_clean_A', 'test_cl_A_B', 'test_reimagenet'], f"Invalid split: {split}"
        dataset_dir = {'test_a': 'imagenet-a', 'test_r': 'imagenet-r', 'test_object_net': 'objectnet',
                       'test_sketch': 'sketch', 'test_v2': 'imagenetv2-matched-frequency-format-val',
                       'test_counter_animal': 'LAION-final', 'test_c_an_common': 'LAION-final',
                       'test_c_an_counter': 'LAION-final', 'test_st_dogs': 'StanfordDogs'}.get(split, 'imagenet_pytorch')
        folder_name_split = {'train': 'train', 'test': 'val', 'test_hin': 'val',
                             'test_clean_A': 'val', 'test_cl_A_B': 'val', 'test_reimagenet': 'val',
                             'test_object_net': 'images', 'test_st_dogs': 'Images'}.get(split, '')
        return dataset_dir, folder_name_split

    def _get_img_name(self, img_path):
        """Get the image name from the path.
        For splits ['test_r', 'test_sketch', 'test_counter_animal'] the filenames overlap, so we need to add the folder name for uniqueness
        Eg 'n01443537/art_0.jpg' """
        if self.split in ['test_r', 'test_sketch']:
            return '/'.join(img_path.split('/')[-2:])
        elif self.split in ['test_counter_animal', 'test_c_an_common', 'test_c_an_counter']:
            return '/'.join(img_path.split('/')[-3:])
        else: return Path(img_path).name


def get_hin_labels():
    """ HardImageNet labels """
    return [379, 416, 433, 537, 602, 655, 706, 746, 785, 795, 801, 810, 837, 890, 981]

def get_object_net_metadata(object_net_dir):
    """
    Taken from: https://github.com/diffusion-classifier/diffusion-classifier/blob/master/diffusion/dataset/objectnet.py
    All files are part of the official ObjectNet dataset.
    """
    metadata = Path(object_net_dir) / 'mappings'

    with open(metadata / 'folder_to_objectnet_label.json', 'r') as f:
        folder_map = json.load(f)
        folder_map = {v: k for k, v in folder_map.items()}
    with open(metadata / 'objectnet_to_imagenet_1k.json', 'r') as f:
        objectnet_map = json.load(f)

    with open(metadata / 'pytorch_to_imagenet_2012_id.json', 'r') as f:
        pytorch_map = json.load(f)
        pytorch_map = {v: k for k, v in pytorch_map.items()}

    with open(metadata / 'imagenet_to_label_2012_v2', 'r') as f:
        imagenet_map = {v.strip(): str(pytorch_map[i]) for i, v in enumerate(f)}

    folder_to_ids, class_sublist = {}, []
    for objectnet_name, imagenet_names in objectnet_map.items():
        imagenet_names = imagenet_names.split('; ')
        imagenet_ids = [int(imagenet_map[imagenet_name]) for imagenet_name in imagenet_names]
        class_sublist.extend(imagenet_ids)
        folder_to_ids[folder_map[objectnet_name]] = imagenet_ids

    class_sublist = sorted(class_sublist)
    class_sublist_mask = [(i in class_sublist) for i in range(1000)]
    classname_map = {v: k for k, v in folder_map.items()}

    return class_sublist, class_sublist_mask, folder_to_ids, classname_map


def get_filtered_paths_and_labels_A(df, all_paths_and_labels, path_to_id):
    df_A = df[df['category'] == 'A']
    filtered_paths_and_labels = [p_l for p_l in all_paths_and_labels
                                 if path_to_id(p_l[0]) in df_A.index
                                 and p_l[1] == df_A.loc[path_to_id(p_l[0])]['original_label']]
    assert len(filtered_paths_and_labels) == len(df_A)
    return filtered_paths_and_labels

def get_filtered_paths_and_labels_A_B(df, all_paths_and_labels, path_to_id):
    df_A_B = df[df['category'].isin(['A', 'B'])]
    filtered_paths_and_labels = [(p_l[0], int(proposed_label))
                                 for p_l in all_paths_and_labels
                                 if path_to_id(p_l[0]) in df_A_B.index
                                 and (proposed_label := df_A_B.loc[path_to_id(p_l[0])]['proposed_labels'])]
    assert len(filtered_paths_and_labels) == len(df_A_B)
    return filtered_paths_and_labels
