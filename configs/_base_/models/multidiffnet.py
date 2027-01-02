# model settings
#
# NOTE: MultiDiffNet (https://doi.org/10.11413/nig.59.308) is not part of
# upstream Open-CD. opencd-lite ports the authors' classification model
# and rearranges it for dense prediction, so this config only works with
# opencd-lite.
norm_cfg = dict(type='SyncBN', requires_grad=True)
data_preprocessor = dict(
    type='DualInputSegDataPreProcessor',
    mean=[123.675, 116.28, 103.53] * 2,
    std=[58.395, 57.12, 57.375] * 2,
    bgr_to_rgb=True,
    size_divisor=32,
    pad_val=0,
    seg_pad_val=255,
    test_cfg=dict(size_divisor=32))
model = dict(
    type='DIEncoderDecoder',
    data_preprocessor=data_preprocessor,
    pretrained=None,
    backbone=dict(
        type='MultiDiffNet',
        in_channels=3,
        encoder_channels=(32, 64, 128, 256),
        middle_channels=32,
        attention_channels=32,
        branch_channels=64,
        trunk_channels=256,
        num_trunk_blocks=3,
        refine_channels=32),
    # Deep supervision of the five attention maps (1/16 ... 1/1). The
    # loss is summed over the five maps before loss_weight is applied, so
    # 0.1 keeps the auxiliary total (0.5) below the main loss (1.0).
    # Remove this section to let the attention be learned freely, as in
    # the original classification model.
    auxiliary_head=dict(
        type='DSIdentityHead',
        in_channels=[1, 1, 1, 1, 1],
        in_index=[0, 1, 2, 3, 4],
        input_transform='multiple_select',
        num_classes=2,
        out_channels=1, # support single class
        loss_decode=dict(
            type='mmseg.CrossEntropyLoss', use_sigmoid=True, loss_weight=0.1)),
    decode_head=dict(
        type='IdentityHead',
        in_channels=1,
        in_index=-1,
        num_classes=2,
        out_channels=1, # support single class
        threshold=0.5,
        loss_decode=dict(
            type='mmseg.CrossEntropyLoss', use_sigmoid=True, loss_weight=1.0)),
    # model training and testing settings
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))
