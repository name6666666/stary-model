"""此模块由AI负责"""

from ._vocab_table import vocab, End, Padding
from torch import nn, Tensor
import torch
import os


class StaryModel(nn.Module):
    """用于音乐 token 序列的自回归 Transformer 模型。"""

    def __init__(
        self,
        embedding_dim: int = 128,
        num_layers: int = 6,
        nhead: int = 8,
        dropout: float = 0.1,
        max_sequence_length: int = 4096,
    ) -> None:
        super().__init__()

        if embedding_dim % nhead != 0:
            raise ValueError("embedding_dim 必须能被 nhead 整除")

        self.embed = nn.Embedding(vocab.size, embedding_dim, padding_idx=0)
        self.position = nn.Embedding(max_sequence_length, embedding_dim)
        self.dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=nhead,
            dim_feedforward=embedding_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(embedding_dim),
        )
        self.linear = nn.Linear(embedding_dim, vocab.size)

    def forward(
        self,
        data: Tensor,
        tgt_mask: Tensor | None = None,
        padding_mask: Tensor | None = None,
    ) -> Tensor:
        if data.ndim != 2:
            raise ValueError("data 的形状应为 (batch, sequence)")

        sequence_length = data.size(1)
        if sequence_length > self.position.num_embeddings:
            raise ValueError(
                f"序列长度不能超过 {self.position.num_embeddings}"
            )

        positions = torch.arange(sequence_length, device=data.device)
        embedded = self.embed(data) + self.position(positions).unsqueeze(0)
        embedded = self.dropout(embedded)

        if tgt_mask is None:
            tgt_mask = torch.triu(
                torch.ones(
                    (sequence_length, sequence_length),
                    dtype=torch.bool,
                    device=data.device,
                ),
                diagonal=1,
            )

        hidden = self.transformer(
            embedded,
            mask=tgt_mask,
            src_key_padding_mask=padding_mask,
            is_causal=tgt_mask.dtype == torch.bool,
        )
        return self.linear(hidden)

def loop(
    data: Tensor,
    checkpoint_path: str,
    save_interval: int = 3,
    epochs: int = 100,
    batch_size: int | None = None,
    learning_rate: float = 1e-3,
    resume: bool = False,
):
    """训练自回归模型。

    `data` 的形状为 (batch, sequence)，每个序列相邻 token 构成
    (输入, 下一位置目标) 配对；Padding token（ID 0）不参与损失计算。
    """
    if data.ndim != 2:
        raise ValueError("data 的形状应为 (batch, sequence)")
    if data.size(0) == 0:
        raise ValueError("训练数据不能为空")
    if data.size(1) < 2:
        raise ValueError("每条训练序列至少需要两个 token")

    padding_id = Padding().token_id
    end_id = End().token_id
    end_positions = (data == end_id).long().argmax(dim=1)
    has_end = (data == end_id).any(dim=1)
    lengths = torch.where(has_end, end_positions + 1, (data != padding_id).sum(dim=1))
    useful_length = min(int(lengths.max().item()), data.size(1))
    if useful_length < 2:
        raise ValueError("训练序列中没有有效内容")
    data = data[:, :useful_length]

    if save_interval <= 0:
        raise ValueError("save_interval 必须大于 0")
    if epochs <= 0:
        raise ValueError("epochs 必须大于 0")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    model = StaryModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss(ignore_index=padding_id, label_smoothing=0.05)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    checkpoint_dir = os.path.dirname(os.path.abspath(checkpoint_path))
    os.makedirs(checkpoint_dir, exist_ok=True)

    start_epoch = 1
    if resume and os.path.isfile(checkpoint_path):
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            start_epoch = int(checkpoint.get("epoch", 0)) + 1
            print(f"已恢复训练检查点：epoch {start_epoch - 1}", flush=True)
        except (OSError, RuntimeError, KeyError) as error:
            raise RuntimeError(f"无法加载检查点：{checkpoint_path}") from error
    elif resume:
        raise FileNotFoundError(f"检查点文件不存在：{checkpoint_path}")

    if batch_size is None:
        batch_size = min(4, data.size(0)) if device.type == "cuda" else min(1, data.size(0))
    if batch_size <= 0:
        raise ValueError("batch_size 必须大于 0")

    data = data.to(device)
    print(f"Training device: {device.type}, effective length: {data.size(1)}, batch size: {batch_size}", flush=True)
    model.train()

    epoch = start_epoch - 1

    try:
        for epoch in range(start_epoch, epochs + 1):
            permutation = torch.randperm(data.size(0), device=device)
            total_loss = 0.0
            token_count = 0

            for batch_start in range(0, data.size(0), batch_size):
                indices = permutation[batch_start:batch_start + batch_size]
                batch = data.index_select(0, indices)

                inputs = batch[:, :-1]
                targets = batch[:, 1:]
                padding_mask = inputs.eq(padding_id)

                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                    logits = model(inputs, padding_mask=padding_mask)
                    loss = criterion(
                        logits.reshape(-1, logits.size(-1)),
                        targets.reshape(-1),
                    )

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()

                valid_tokens = targets.ne(0).sum().item()
                total_loss += loss.item() * valid_tokens
                token_count += valid_tokens

            average_loss = total_loss / max(token_count, 1)
            print(f"Epoch {epoch}/{epochs} - loss: {average_loss:.6f}", flush=True)

            if epoch % save_interval == 0:
                torch.save(
                    {
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "loss": average_loss,
                    },
                    checkpoint_path,
                )
                print(f"已保存检查点：{checkpoint_path}", flush=True)

        torch.save(
            {
                "epoch": epochs,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
            },
            checkpoint_path,
        )
        print(f"训练完成，已保存检查点：{checkpoint_path}", flush=True)

    except KeyboardInterrupt:
        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
            },
            checkpoint_path,
        )
        print(f"训练已中断，已保存检查点：{checkpoint_path}", flush=True)

    return model

def predict(
    checkpoint_path: str,
    prefix: Tensor | list[int],
    max_length: int = 1024,
    temperature: float = 0.8,
    top_k: int | None = 40,
    device: str | torch.device | None = None,
) -> Tensor:
    """加载训练检查点，根据已有前缀补全至 End Token。

    参数:
        checkpoint_path: loop 保存的 .pth 检查点路径。
        prefix: 起始 token ID 列表或形状为 (sequence,) 的张量。
        max_length: 可生成的最大序列长度。
        temperature: 采样温度；设为 0 时使用贪心解码。
        top_k: 采样时只保留概率最高的 K 个候选；None 表示不限制。

    返回:
        包含前缀和生成内容的一维 token ID 张量。
    """
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"检查点文件不存在：{checkpoint_path}")
    if max_length <= 0:
        raise ValueError("max_length 必须大于 0")
    if temperature < 0:
        raise ValueError("temperature不能小于0")
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k 必须大于0")

    if isinstance(prefix, Tensor):
        if prefix.ndim != 1:
            raise ValueError("prefix 的形状应为 (sequence,) ")
        prefix_ids = prefix.detach().to(dtype=torch.long).cpu().tolist()
    else:
        prefix_ids = [int(token_id) for token_id in prefix]

    if not prefix_ids:
        raise ValueError("prefix不能为空")
    if any(token_id < 0 or token_id >= vocab.size for token_id in prefix_ids):
        raise ValueError(f"prefix包含非法token ID，应在0~{vocab.size - 1}")

    end_id = End().token_id
    padding_id = Padding().token_id

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    model = StaryModel().to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if "model" in checkpoint:
        model.load_state_dict(checkpoint["model"])
    elif isinstance(checkpoint, dict) and all(
        isinstance(key, str) for key in checkpoint
    ):
        model.load_state_dict(checkpoint)
    else:
        raise RuntimeError("检查点中没有找到模型权重model")

    model.eval()
    generated = prefix_ids[:max_length]

    if end_id in generated or padding_id in generated:
        stop_index = next(
            index
            for index, token_id in enumerate(generated)
            if token_id in (end_id, padding_id)
        )
        return torch.tensor(generated[:stop_index + 1], dtype=torch.long)

    with torch.no_grad():
        while len(generated) < max_length:
            if len(generated) > model.position.num_embeddings:
                break

            input_ids = torch.tensor([generated], dtype=torch.long, device=device)
            logits = model(input_ids)[:, -1, :]

            logits[:, padding_id] = float("-inf")
            if len(generated) - len(prefix_ids) < 32:
                logits[:, end_id] = float("-inf")

            if len(generated) >= 3:
                last_id = generated[-1]
                if generated[-1] == generated[-2] == generated[-3]:
                    logits[:, last_id] = float("-inf")

            if temperature == 0:
                next_id = int(torch.argmax(logits, dim=-1).item())
            else:
                logits = logits / temperature
                if top_k is not None:
                    values, indices = torch.topk(logits, k=min(top_k, logits.size(-1)))
                    filtered = torch.full_like(logits, float("-inf"))
                    filtered.scatter_(1, indices, values)
                    logits = filtered

                probabilities = torch.softmax(logits, dim=-1)
                next_id = int(torch.multinomial(probabilities, num_samples=1).item())

            generated.append(next_id)
            if next_id in (end_id, padding_id):
                break

    return torch.tensor(generated, dtype=torch.long)

__all__ = ['StaryModel', 'loop', 'predict']
