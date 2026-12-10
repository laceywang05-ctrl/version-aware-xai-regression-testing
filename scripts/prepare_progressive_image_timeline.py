"""Train nine related digit CNN versions for 20 epochs each.

Each version changes one setting of the best earlier validation design. Parent
versions are explicit; held-out test samples never choose a parent.
"""

from __future__ import annotations

from copy import deepcopy
from io import BytesIO
import json
import math
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from xai_regression.neural_explanations import TorchImageClassifier, _torch

OUTPUT = Path(__file__).resolve().parents[1] / 'artifacts' / 'progressive_digits_cnn_evolution'
FEATURES = [f'pixel_{i}' for i in range(64)]
EPOCHS = 20
CHANGES = [
    ('basic_cnn', {}, 'Initial two-convolution CNN'),
    ('batch_norm', {'batch_norm': True}, 'Add batch normalization'),
    ('wider_channels', {'channels': (12, 24)}, 'Increase channels from 8/16 to 12/24'),
    ('third_conv', {'third_conv': True}, 'Add a third convolution'),
    ('light_augmentation', {'augmentation': True}, 'Add light training-only rotation and translation'),
    ('dropout', {'dropout': 0.15}, 'Add 15% dropout before classification'),
    ('weight_decay', {'weight_decay': 0.0001}, 'Add Adam weight decay'),
    ('cosine_schedule', {'cosine_schedule': True}, 'Add cosine learning-rate decay'),
    ('label_smoothing', {'label_smoothing': 0.05}, 'Add mild label smoothing'),
]


def build_network(torch, config):
    first, second = config['channels']
    layers = [torch.nn.Conv2d(1, first, 3, padding=1)]
    if config['batch_norm']:
        layers.append(torch.nn.BatchNorm2d(first))
    layers.extend([torch.nn.ReLU(), torch.nn.Conv2d(first, second, 3, padding=1)])
    if config['batch_norm']:
        layers.append(torch.nn.BatchNorm2d(second))
    layers.append(torch.nn.ReLU())
    if config['third_conv']:
        layers.append(torch.nn.Conv2d(second, second, 3, padding=1))
        if config['batch_norm']:
            layers.append(torch.nn.BatchNorm2d(second))
        layers.append(torch.nn.ReLU())
    layers.extend([torch.nn.AdaptiveAvgPool2d((4, 4)), torch.nn.Flatten(),
                   torch.nn.Linear(second * 16, 32), torch.nn.ReLU()])
    if config['dropout']:
        layers.append(torch.nn.Dropout(config['dropout']))
    layers.append(torch.nn.Linear(32, 10))
    return torch.nn.Sequential(*layers)


def augment(torch, images):
    count = len(images)
    angle = (torch.rand(count) * 2 - 1) * math.radians(7)
    shift = (torch.rand(count, 2) * 2 - 1) * 0.075
    theta = torch.zeros(count, 2, 3, dtype=images.dtype)
    theta[:, 0, 0], theta[:, 0, 1] = angle.cos(), -angle.sin()
    theta[:, 1, 0], theta[:, 1, 1] = angle.sin(), angle.cos()
    theta[:, :, 2] = shift
    grid = torch.nn.functional.affine_grid(theta, images.size(), align_corners=False)
    return torch.nn.functional.grid_sample(images, grid, align_corners=False)


def validate(torch, network, loader, criterion):
    network.eval()
    right, total, loss_sum = 0, 0, 0.0
    with torch.no_grad():
        for images, labels in loader:
            logits = network(images)
            right += int((logits.argmax(1) == labels).sum())
            loss_sum += float(criterion(logits, labels)) * len(labels)
            total += len(labels)
    return right / total, loss_sum / total


def train_version(torch, config, training, validation):
    torch.manual_seed(42)
    network = build_network(torch, config)
    optimizer = torch.optim.Adam(network.parameters(), lr=0.0015,
                                 weight_decay=config['weight_decay'])
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS,
                                                           eta_min=0.00015)
                 if config['cosine_schedule'] else None)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=config['label_smoothing'])
    train_loader = torch.utils.data.DataLoader(training, batch_size=64, shuffle=True,
                                               generator=torch.Generator().manual_seed(42))
    val_loader = torch.utils.data.DataLoader(validation, batch_size=128)
    best_score, best_loss, best_epoch, best_weights = -1.0, float('inf'), 0, None
    history = []
    for epoch in range(1, EPOCHS + 1):
        network.train()
        for images, labels in train_loader:
            if config['augmentation']:
                images = augment(torch, images)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(network(images), labels)
            loss.backward()
            optimizer.step()
        score, val_loss = validate(torch, network, val_loader, criterion)
        history.append({'epoch': epoch, 'validation_accuracy': round(score, 6),
                        'validation_loss': round(val_loss, 6)})
        if score > best_score or (score == best_score and val_loss < best_loss):
            best_score, best_loss, best_epoch = score, val_loss, epoch
            best_weights = deepcopy(network.state_dict())
        if scheduler:
            scheduler.step()
    network.load_state_dict(best_weights)
    network.eval()
    return network, best_epoch, best_score, best_loss, history


def main():
    torch = _torch()
    torch.set_num_threads(2)
    digits = load_digits()
    all_indices = np.arange(len(digits.target))
    dev, test = train_test_split(all_indices, test_size=0.30,
                                 stratify=digits.target, random_state=42)
    train, validation = train_test_split(dev, test_size=0.20,
                                         stratify=digits.target[dev], random_state=43)
    display, _ = train_test_split(test, train_size=180,
                                  stratify=digits.target[test], random_state=44)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(digits.data[display], columns=FEATURES)
    frame.insert(0, 'sample_id', [f'digit-{i:04d}' for i in display])
    frame.insert(1, 'image_filename', [f'digits/digit-{i:04d}.png' for i in display])
    frame['target'] = digits.target[display]
    frame.to_csv(OUTPUT / 'samples.csv', index=False)
    with ZipFile(OUTPUT / 'images.zip', 'w', compression=ZIP_DEFLATED) as archive:
        for index in display:
            buffer = BytesIO()
            Image.fromarray(np.uint8(digits.images[index] * (255 / 16))).save(buffer, format='PNG')
            archive.writestr(f'digits/digit-{index:04d}.png', buffer.getvalue())
    manifest = {'task': 'classification', 'label_column': 'target', 'id_column': 'sample_id',
                'image_column': 'image_filename', 'image_shape': [8, 8],
                'feature_columns': FEATURES,
                'class_names': {str(i): f'digit {i}' for i in range(10)},
                'dataset_note': 'Digits 8x8; fixed 1005 train, 252 validation, 180 uploaded held-out test rows.',
                'trusted_model_files': True, 'explanation_method': 'auto'}
    (OUTPUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')

    def dataset(indices):
        return torch.utils.data.TensorDataset(
            torch.tensor(digits.images[indices, None, :, :] / 16, dtype=torch.float32),
            torch.tensor(digits.target[indices], dtype=torch.long))

    training, validation_data = dataset(train), dataset(validation)
    base = {'channels': (8, 16), 'batch_norm': False, 'third_conv': False,
            'augmentation': False, 'dropout': 0.0, 'weight_decay': 0.0,
            'cosine_schedule': False, 'label_smoothing': 0.0}
    records, configs = [], {}
    for version, (slug, patch, description) in enumerate(CHANGES, start=1):
        parent = (max(records, key=lambda r: (r['best_validation_accuracy'],
                                             -r['best_validation_loss']))['version']
                  if records else None)
        config = dict(configs[parent]) if parent else dict(base)
        config.update(patch)
        configs[version] = config
        network, best_epoch, accuracy, loss, history = train_version(
            torch, config, training, validation_data)
        filename = f'model_v{version:02d}_{slug}' + (f'_from_v{parent:02d}' if parent else '') + '.joblib'
        wrapper = TorchImageClassifier(network, (8, 8), list(range(10)), scale=16.0)
        joblib.dump(wrapper, OUTPUT / filename)
        record = {'version': version, 'parent_version': parent, 'filename': filename,
                  'change': description, 'training_epochs': EPOCHS,
                  'saved_checkpoint_epoch': best_epoch,
                  'best_validation_accuracy': round(accuracy, 6),
                  'best_validation_loss': round(loss, 6),
                  'architecture_parameters': sum(p.numel() for p in network.parameters()),
                  'configuration': config, 'training_history': history}
        records.append(record)
        print(f'V{version} from {"V" + str(parent) if parent else "scratch"}: '
              f'validation accuracy={accuracy:.3f}; checkpoint epoch={best_epoch}/20')

    # The held-out rows are evaluated only after all parent and design choices.
    labels = digits.target[display]
    for record in records:
        model = joblib.load(OUTPUT / record['filename'])
        predicted = model.predict(frame[FEATURES])
        record['heldout_accuracy'] = round(float(accuracy_score(labels, predicted)), 6)
        record['heldout_macro_f1'] = round(float(f1_score(labels, predicted, average='macro')), 6)
    guide = {
        'purpose': 'Nine separately trained CNN design versions; each runs 20 epochs. Staged demonstration, not historical releases.',
        'dataset': 'scikit-learn 8x8 handwritten digits, 10 classes',
        'training_rows': len(train), 'validation_rows': len(validation),
        'heldout_split_rows': len(test), 'uploaded_heldout_rows': len(display),
        'parent_policy': 'Best earlier validation accuracy; lower validation loss breaks ties. Test rows never choose parents.',
        'checkpoint_policy': 'Train all 20 epochs; save the best validation checkpoint.',
        'explanation_method': 'Grad-CAM from the last convolutional layer',
        'version_order': records,
        'review_flow': 'Create with V1-V5 plus samples.csv, manifest.json, images.zip; append V6-V9 in order.'}
    (OUTPUT / 'TIMELINE_GUIDE.json').write_text(json.dumps(guide, indent=2) + '\n', encoding='utf-8')
    columns = ['version', 'parent_version', 'filename', 'change', 'training_epochs',
               'saved_checkpoint_epoch', 'best_validation_accuracy', 'heldout_accuracy']
    pd.DataFrame([{name: item[name] for name in columns} for item in records]).to_csv(
        OUTPUT / 'VERSION_LINEAGE.csv', index=False)
    print(f'Saved {len(records)} named CNN versions to {OUTPUT}')


if __name__ == '__main__':
    main()
