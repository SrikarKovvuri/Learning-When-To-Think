"""Single-image arithmetic counts for torchvision ResNet-18 at 224 x 224."""
from .models import DIMS, EXITS


def conv_bn(side, inputs, outputs, kernel):
    # Bias-free convolution (2 operations per MAC), then inference BN scale + shift.
    return side**2 * outputs * (2 * inputs * kernel**2 + 2)


def stage(side, inputs, outputs):
    # Two BasicBlocks. Only the first block can change resolution/width.
    main = conv_bn(side, inputs, outputs, 3) + 3 * conv_bn(side, outputs, outputs, 3)
    skip = conv_bn(side, inputs, outputs, 1) if inputs != outputs else 0
    # Two residual additions and four ReLUs.
    return main + skip + 6 * side**2 * outputs


def ledger():
    stem = conv_bn(112, 3, 64, 7) + 112**2 * 64 + 8 * 56**2 * 64
    blocks = [stage(56, 64, 64), stage(28, 64, 128), stage(14, 128, 256), stage(7, 256, 512)]
    increments = [stem + blocks[0] + blocks[1], blocks[2], blocks[3]]
    # Average pool: N-1 adds and one division. Linear: d MACs including bias.
    heads = [d * (side**2 + 2) for d, side in zip(DIMS, (28, 14, 7))]
    # abs, sigmoid (negate, exp, add, reciprocal), threshold comparison.
    decision = 6
    fixed, routed = [], []
    for i in range(3):
        backbone = sum(increments[:i + 1])
        fixed.append(backbone + heads[i] + 1)  # one returned class comparison
        routed.append(backbone + sum(heads[:i + 1]) + min(i + 1, 2) * decision + 1)
    return dict(stem=stem, layers=blocks, heads=heads, confidence_decision=decision,
                fixed=dict(zip(EXITS, fixed)), confidence=dict(zip(EXITS, routed)),
                reference=fixed[-1])
