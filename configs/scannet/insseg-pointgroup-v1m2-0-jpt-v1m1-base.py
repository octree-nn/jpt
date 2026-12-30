_base_ = ["./insseg-pointgroup-v1m2-0-jpt-v1m1-small.py"]

# model settings
model = dict(
    backbone_out_channels=256,
    backbone=dict(
        embed_dim=768,
        depth=12,
        num_heads=12,
        up_mlp_dim=256,
        global_attn_num=0,
        with_pre_layer=True,
    ),
)
