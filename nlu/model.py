"""Joint intent classification + slot-filling transformer model."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class JointNLU(nn.Module):
    """Transformer encoder with two heads:
       - intent classification from the [CLS] token
       - per-token slot tagging (BIO) from all token representations.
    """

    def __init__(self, vocab_size, n_intents, n_slots,
                 dim=128, n_layers=3, n_heads=4, dropout=0.1,
                 max_len=128, pad_id=0):
        super().__init__()
        self.pad_id = pad_id
        self.dim = dim

        self.embed = nn.Embedding(vocab_size, dim, padding_idx=pad_id)
        self.pos_embed = nn.Embedding(max_len, dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=n_heads, dim_feedforward=dim * 4,
            dropout=dropout, batch_first=True, activation='gelu',
            norm_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.intent_head = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, n_intents))
        self.slot_head = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, n_slots))

    def forward(self, input_ids, attn_mask):
        B, L = input_ids.size()
        pos = torch.arange(L, device=input_ids.device).unsqueeze(0).expand(B, L)
        h = self.embed(input_ids) + self.pos_embed(pos)

        # key_padding_mask: True at positions to be MASKED (ignored)
        key_padding_mask = ~attn_mask.bool()
        h = self.encoder(h, src_key_padding_mask=key_padding_mask)

        intent_logits = self.intent_head(h[:, 0])          # (B, n_intents)
        slot_logits = self.slot_head(h)                     # (B, L, n_slots)
        return intent_logits, slot_logits

    def loss(self, intent_logits, slot_logits, intent_ids, slot_ids):
        intent_loss = F.cross_entropy(intent_logits, intent_ids)
        slot_loss = F.cross_entropy(
            slot_logits.view(-1, slot_logits.size(-1)),
            slot_ids.view(-1), ignore_index=-100)
        return intent_loss + slot_loss, intent_loss, slot_loss
