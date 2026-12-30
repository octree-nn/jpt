_base_ = ["./semseg-jpt-v1m1-small.py"]

clip_grad = None

model = dict(
    backbone_out_channels=256,
    backbone=dict(
        type="JPTV1m2",
        embed_dim=768,
        num_heads=12,
        up_mlp_dim=256,
        use_checkpoint=True,
        token_keep_ratio=0.75,
    ),
)

optimizer = dict(type="AdamW", lr=0.002, weight_decay=0.01)
