import tensorflow as tf
import keras
from keras import layers, ops
import config

class RMSNorm(layers.Layer):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.dim = dim

    def build(self, input_shape):
        self.weight = self.add_weight(
            shape=(self.dim,),
            initializer="ones",
            trainable=True,
            name="weight"
        )

    def call(self, x):
        rms = ops.sqrt(ops.mean(ops.square(x), axis=-1, keepdims=True) + self.eps)
        return (x / rms) * self.weight

def compute_rope(seq_len, head_dim, base=10000.0):
    positions = ops.arange(0, head_dim, 2, dtype="float32")
    inv_freq = 1.0 / (base ** (positions / head_dim))
    t = ops.arange(seq_len, dtype="float32")
    freqs = ops.outer(t, inv_freq)
    cos = ops.cos(freqs)
    sin = ops.sin(freqs)
    return cos, sin

def apply_rope(q, k, cos, sin):
    def rotate_half(x):
        x1, x2 = ops.split(x, 2, axis=-1)
        return ops.concatenate([-x2, x1], axis=-1)

    cos = ops.expand_dims(ops.expand_dims(cos, 0), 0)
    sin = ops.expand_dims(ops.expand_dims(sin, 0), 0)
    cos = ops.concatenate([cos, cos], axis=-1)
    sin = ops.concatenate([sin, sin], axis=-1)

    q_rot = (q * cos) + (rotate_half(q) * sin)
    k_rot = (k * cos) + (rotate_half(k) * sin)

    return q_rot, k_rot

class GroupedQueryAttention(layers.Layer):
    def __init__(self, embed_dim, num_heads, num_kv_heads=None, dropout=0.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        self.head_dim = embed_dim // num_heads
        self.kv_groups = num_heads // self.num_kv_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = layers.Dense(embed_dim, use_bias=False)
        self.k_proj = layers.Dense(self.num_kv_heads * self.head_dim, use_bias=False)
        self.v_proj = layers.Dense(self.num_kv_heads * self.head_dim, use_bias=False)
        self.o_proj = layers.Dense(embed_dim, use_bias=False)
        self.attn_dropout = layers.Dropout(dropout)

    def call(self, inputs, training=False, **kwargs):
        x = inputs["x"]
        cos = inputs["cos"]
        sin = inputs["sin"]
        mask = inputs.get("mask", None)

        batch_size = ops.shape(x)[0]
        seq_len = ops.shape(x)[1]

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = ops.reshape(q, (batch_size, seq_len, self.num_heads, self.head_dim))
        q = ops.transpose(q, (0, 2, 1, 3))

        k = ops.reshape(k, (batch_size, seq_len, self.num_kv_heads, self.head_dim))
        k = ops.transpose(k, (0, 2, 1, 3))

        v = ops.reshape(v, (batch_size, seq_len, self.num_kv_heads, self.head_dim))
        v = ops.transpose(v, (0, 2, 1, 3))

        q, k = apply_rope(q, k, cos, sin)

        if self.kv_groups > 1:
            k = ops.repeat(k, self.kv_groups, axis=1)
            v = ops.repeat(v, self.kv_groups, axis=1)

        attn = ops.matmul(q, ops.transpose(k, (0, 1, 3, 2))) * self.scale

        if mask is not None:
            attn = ops.where(mask == 0, -1e9, attn)

        attn = ops.softmax(attn, axis=-1)
        attn = self.attn_dropout(attn, training=training)

        out = ops.matmul(attn, v)
        out = ops.transpose(out, (0, 2, 1, 3))
        out = ops.reshape(out, (batch_size, seq_len, self.embed_dim))

        return self.o_proj(out)

class SwiGLU(layers.Layer):
    def __init__(self, embed_dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.w1 = layers.Dense(hidden_dim, use_bias=False)
        self.w2 = layers.Dense(embed_dim, use_bias=False)
        self.w3 = layers.Dense(hidden_dim, use_bias=False)
        self.dropout = layers.Dropout(dropout)

    def call(self, x, training=False):
        gate = ops.silu(self.w1(x))
        up = self.w3(x)
        return self.dropout(self.w2(gate * up), training=training)

class ImprovedTransformerBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim,
                 num_kv_heads=None, dropout=0.1):
        super().__init__()

        self.attn_norm = RMSNorm(embed_dim)
        self.ffn_norm = RMSNorm(embed_dim)

        self.attn = GroupedQueryAttention(
            embed_dim, num_heads, num_kv_heads, dropout
        )

        swiglu_dim = int(ff_dim * 2 / 3)
        swiglu_dim = ((swiglu_dim + 63) // 64) * 64

        self.ffn = SwiGLU(embed_dim, swiglu_dim, dropout)
        self.dropout = layers.Dropout(dropout)

    def call(self, inputs, training=False, **kwargs):
        x = inputs["x"]
        cos = inputs["cos"]
        sin = inputs["sin"]
        mask = inputs.get("mask", None)

        attn_input = {"x": self.attn_norm(x), "cos": cos, "sin": sin, "mask": mask}
        attn_out = self.attn(attn_input, training=training)
        h = x + self.dropout(attn_out, training=training)

        out = h + self.ffn(self.ffn_norm(h), training=training)

        return {"x": out, "cos": cos, "sin": sin, "mask": mask}

class ImprovedGPT(keras.Model):
    def __init__(self, vocab_size, embed_dim, num_heads, num_layers,
                 ff_dim, max_len, num_kv_heads=None, dropout=0.1,
                 tie_weights=True, rope_base=10000.0):
        super().__init__()

        self.embed_dim = embed_dim
        self.max_len = max_len
        self.vocab_size = vocab_size
        self.tie_weights = tie_weights
        self.head_dim = embed_dim // num_heads
        self.rope_base = rope_base

        self.token_emb = layers.Embedding(
            vocab_size, embed_dim,
            embeddings_initializer=keras.initializers.TruncatedNormal(stddev=0.02)
        )

        self.embed_dropout = layers.Dropout(dropout)

        self.blocks = [
            ImprovedTransformerBlock(
                embed_dim, num_heads, ff_dim, num_kv_heads, dropout
            )
            for _ in range(num_layers)
        ]

        self.final_norm = RMSNorm(embed_dim)

        if not tie_weights:
            self.lm_head = layers.Dense(vocab_size, use_bias=False)

    def call(self, inputs, training=False):
        seq_len = ops.shape(inputs)[1]

        x = self.token_emb(inputs)
        x = x * ops.sqrt(ops.cast(self.embed_dim, dtype=x.dtype))
        x = self.embed_dropout(x, training=training)

        cos, sin = compute_rope(seq_len, self.head_dim, self.rope_base)

        i = ops.arange(seq_len)[:, None]
        j = ops.arange(seq_len)
        mask = ops.cast(i >= j, dtype="float32")
        mask = ops.reshape(mask, (1, 1, seq_len, seq_len))

        block_input = {"x": x, "cos": cos, "sin": sin, "mask": mask}

        for block in self.blocks:
            block_input = block(block_input, training=training)

        x = block_input["x"]

        x = self.final_norm(x)

        if self.tie_weights:
            logits = ops.matmul(x, ops.transpose(self.token_emb.embeddings))
        else:
            logits = self.lm_head(x)

        return logits

def build_model():
    model = ImprovedGPT(
        vocab_size=config.VOCAB_SIZE,
        embed_dim=config.EMBED_DIM,
        num_heads=config.NUM_HEADS,
        num_layers=config.NUM_LAYERS,
        ff_dim=config.FF_DIM,
        max_len=config.MAX_LEN,
        num_kv_heads=getattr(config, 'NUM_KV_HEADS', config.NUM_HEADS // 2),
        dropout=config.DROPOUT,
        tie_weights=True,
        rope_base=10000.0
    )

    total_steps = getattr(config, 'TOTAL_STEPS', 100000)

    lr_schedule = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=config.LEARNING_RATE,
        decay_steps=total_steps,
        alpha=0.1
    )

    optimizer = keras.optimizers.AdamW(
        learning_rate=lr_schedule,
        weight_decay=getattr(config, 'WEIGHT_DECAY', 0.01),
        beta_1=0.9,
        beta_2=0.95,
        epsilon=1e-8,
        clipnorm=getattr(config, 'GRAD_CLIP', 1.0)
    )

    loss = keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    model.compile(
        optimizer=optimizer,
        loss=loss,
        jit_compile=True
    )

    return model

class SimpleGPT(keras.Model):
    def __init__(self, vocab_size, embed_dim, num_heads, num_layers,
                 ff_dim, max_len, dropout=0.1):
        super().__init__()

        self.embed_dim = embed_dim
        self.max_len = max_len

        self.token_emb = layers.Embedding(vocab_size, embed_dim)
        self.pos_emb = layers.Embedding(max_len, embed_dim)
        self.dropout = layers.Dropout(dropout)

        self.blocks = []
        for _ in range(num_layers):
            self.blocks.append({
                "attn": layers.MultiHeadAttention(
                    num_heads=num_heads,
                    key_dim=embed_dim // num_heads,
                    dropout=dropout
                ),
                "ffn": keras.Sequential([
                    layers.Dense(ff_dim, activation="gelu"),
                    layers.Dense(embed_dim),
                    layers.Dropout(dropout)
                ]),
                "norm1": layers.LayerNormalization(epsilon=1e-6),
                "norm2": layers.LayerNormalization(epsilon=1e-6),
                "dropout": layers.Dropout(dropout)
            })

        self.final_norm = layers.LayerNormalization(epsilon=1e-6)
        self.lm_head = layers.Dense(vocab_size)

    def call(self, inputs, training=False):
        seq_len = ops.shape(inputs)[1]
        positions = ops.arange(seq_len)

        x = self.token_emb(inputs) + self.pos_emb(positions)
        x = self.dropout(x, training=training)

        i = ops.arange(seq_len)[:, None]
        j = ops.arange(seq_len)
        causal_mask = ops.cast(i >= j, dtype="bool")

        for block in self.blocks:
            attn_out = block["attn"](
                query=block["norm1"](x),
                value=block["norm1"](x),
                attention_mask=causal_mask,
                training=training
            )
            x = x + block["dropout"](attn_out, training=training)

            ffn_out = block["ffn"](block["norm2"](x), training=training)
            x = x + ffn_out

        x = self.final_norm(x)
        logits = self.lm_head(x)

        return logits

def build_simple_model():
    model = SimpleGPT(
        vocab_size=config.VOCAB_SIZE,
        embed_dim=config.EMBED_DIM,
        num_heads=config.NUM_HEADS,
        num_layers=config.NUM_LAYERS,
        ff_dim=config.FF_DIM,
        max_len=config.MAX_LEN,
        dropout=config.DROPOUT
    )

    optimizer = keras.optimizers.AdamW(
        learning_rate=config.LEARNING_RATE,
        weight_decay=0.01
    )

    loss = keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    model.compile(
        optimizer=optimizer,
        loss=loss,
        jit_compile=True
    )

    return model
