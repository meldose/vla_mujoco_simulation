#!/usr/bin/env python3
"""Tiny CPU-only language selector for the scripted G1 pick-and-place demo.

This is not a pretrained VLA: a NumPy classifier chooses one of three known
objects; camera detection and action generation are separate scripted stages.
"""
import argparse
from pathlib import Path
import re
import numpy as np

MODEL = Path(__file__).with_name('g1_vla_lite_weights.npz')
CLASSES = ('block', 'can', 'ball')
VOCAB = ('red', 'block', 'cube', 'blue', 'can', 'cylinder', 'yellow', 'ball', 'sphere')
SYNONYMS = (('red', 'block', 'cube'), ('blue', 'can', 'cylinder'), ('yellow', 'ball', 'sphere'))


def features(text):
    words = set(re.findall(r'[a-z]+', text.lower()))
    return np.array([float(w in words) for w in VOCAB], dtype=np.float64)


def train(path=MODEL):
    # Synthetic instructions cover the known color and object-name synonyms.
    inputs, labels = [], []
    for i, words in enumerate(SYNONYMS):
        for word in words:
            for template in ('pick up the {}', 'move the {} to the destination', 'place the {}'):
                inputs.append(features(template.format(word)))
                labels.append(i)
        inputs.append(features(f'pick up the {words[0]} {words[1]}'))
        labels.append(i)
    x = np.asarray(inputs)
    y = np.eye(len(CLASSES))[labels]
    weights = np.zeros((len(VOCAB), len(CLASSES)))
    bias = np.zeros(len(CLASSES))
    for _ in range(1200):
        logits = x @ weights + bias
        scores = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = scores / scores.sum(axis=1, keepdims=True)
        gradient = (probs - y) / len(x)
        weights -= .5 * (x.T @ gradient + .0005 * weights)
        bias -= .5 * gradient.sum(axis=0)
    np.savez(path, weights=weights, bias=bias, vocab=np.asarray(VOCAB), classes=np.asarray(CLASSES))
    print(f'Trained small language selector on {len(x)} synthetic examples: {path}')


def select(text, path=MODEL):
    if not path.exists():
        raise ValueError(f'Policy file not found: {path}. Run python3 g1_vla_lite.py --train')
    with np.load(path, allow_pickle=False) as data:
        if tuple(data['vocab'].tolist()) != VOCAB or tuple(data['classes'].tolist()) != CLASSES:
            raise ValueError('Policy vocabulary or class names do not match this script')
        weights, bias = data['weights'], data['bias']
    if (weights.shape != (len(VOCAB), len(CLASSES)) or bias.shape != (len(CLASSES),)
            or not np.isfinite(weights).all() or not np.isfinite(bias).all()):
        raise ValueError('Policy weights have an invalid shape or contain non-finite values')
    x = features(text)
    if not x.any():
        raise ValueError('Instruction must name a known object or color: red block, blue can, or yellow ball')
    # Reject conflicting names instead of silently choosing one.
    present = [i for i in range(3) if x[i*3:(i+1)*3].any()]
    if len(present) != 1:
        raise ValueError('Instruction must refer to exactly one known object')
    logits = x @ weights + bias
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    choice = int(np.argmax(probs))
    if choice != present[0]:
        raise ValueError('Policy prediction conflicts with the object named in the instruction')
    if probs[choice] < .6:
        raise ValueError('The object selector is not confident enough')
    return CLASSES[choice], float(probs[choice])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', action='store_true', help='train selector on synthetic example instructions')
    parser.add_argument('--instruction', help='test an instruction')
    args = parser.parse_args()
    if args.train:
        train()
    if args.instruction:
        name, confidence = select(args.instruction)
        print(f'Selected {name} (classifier confidence {confidence:.3f})')
    if not args.train and not args.instruction:
        parser.print_help()


if __name__ == '__main__':
    main()
