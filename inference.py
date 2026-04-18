import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import hashlib
import sys

# Persistent state across tokens
_persistent_grid = None
_persistent_pos = None

def render_kv_fingerprint(kv_state, width=60, height=12):
    """Minimal ssh-keygen-style randomart from KV cache - with persistence and decay."""
    global _persistent_grid, _persistent_pos
    
    # Initialize persistent state
    if _persistent_grid is None:
        _persistent_grid = [[0 for _ in range(width)] for _ in range(height)]
        _persistent_pos = [width // 2, height // 2]
    
    # DECAY: Fade old state by 10% each token
    for y in range(height):
        for x in range(width):
            _persistent_grid[y][x] = int(_persistent_grid[y][x] * 0.85)
    
    if kv_state is None:
        # Just render current state
        chars = " .-+=*BOX@%&#^/~"
        lines = []
        for row in _persistent_grid:
            line = "".join(chars[min(15, val)] for val in row)
            lines.append(line)
        return lines
    
    tensors = []
    if hasattr(kv_state, 'layers'):
        for layer in kv_state.layers:
            if hasattr(layer, 'keys') and layer.keys is not None:
                tensors.append(layer.keys.flatten())
            if hasattr(layer, 'values') and layer.values is not None:
                tensors.append(layer.values.flatten())
    elif hasattr(kv_state, 'key_cache') and hasattr(kv_state, 'value_cache'):
        for k in kv_state.key_cache:
            if k is not None and hasattr(k, 'flatten'):
                tensors.append(k.flatten())
        for v in kv_state.value_cache:
            if v is not None and hasattr(v, 'flatten'):
                tensors.append(v.flatten())
    elif isinstance(kv_state, (list, tuple)):
        for layer in kv_state:
            if isinstance(layer, tuple) and len(layer) == 2:
                k, v = layer
                if k is not None and hasattr(k, 'flatten'):
                    tensors.append(k.flatten())
                if v is not None and hasattr(v, 'flatten'):
                    tensors.append(v.flatten())
            elif hasattr(layer, 'flatten'):
                tensors.append(layer.flatten())
    elif hasattr(kv_state, 'flatten'):
        tensors.append(kv_state.flatten())
    
    if not tensors:
        chars = " .-+=*BOX@%&#^/~"
        lines = []
        for row in _persistent_grid:
            line = "".join(chars[min(15, val)] for val in row)
            lines.append(line)
        return lines
    
    # Get ALL KV values for hashing
    kv_concat = torch.cat(tensors)
    sample_size = min(4096, kv_concat.numel())
    sampled = kv_concat[:sample_size]
    vals = sampled.cpu().float()
    
    vals_scaled = ((vals - vals.mean()) / (vals.std() + 1e-8) * 1000).abs()
    hash_input = vals_scaled.numpy().astype('int32').tobytes()
    
    hash1 = hashlib.sha256(hash_input).digest()
    hash2 = hashlib.sha256(hash_input + b"salt1").digest()
    all_hash = bytearray(hash1 + hash2)
    
    chars = " .-+=*BOX@%&#^/~"
    
    x, y = _persistent_pos
    
    # Walk and add new contribution
    for i in range(0, len(all_hash), 2):
        if i + 1 >= len(all_hash):
            break
        byte1 = all_hash[i]
        byte2 = all_hash[i + 1]
        dx = (byte1 % 3) - 1
        dy = (byte2 % 3) - 1
        x = max(1, min(width - 2, x + dx))
        y = max(1, min(height - 2, y + dy))
        _persistent_grid[y][x] = min(15, _persistent_grid[y][x] + 3)
    
    # Sprinkle values
    for i in range(min(1000, len(vals))):
        val = vals[i].item()
        gx = (i * 31) % width
        gy = (i * 17) % height
        intensity = min(15, int(abs(val) * 30) % 16)
        _persistent_grid[gy][gx] = max(_persistent_grid[gy][gx], intensity)
    
    # Save position for next token
    _persistent_pos = [x, y]
    
    lines = []
    for row in _persistent_grid:
        line = "".join(chars[min(15, val)] for val in row)
        lines.append(line)
    
    return lines


def main():
    global _persistent_grid, _persistent_pos
    
    # Hide cursor, clear screen
    sys.stdout.write("\033[?25l\033[2J\033[H")
    sys.stdout.flush()
    
    model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    sys.stdout.write("Loading...\n")
    sys.stdout.flush()
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float32,
        device_map="cpu"
    )
    model.eval()
    
    prompt = "Write a short story about a robot who discovers emotions:\n\n"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_ids = inputs.input_ids
    
    generated = prompt
    max_new = 200
    
    # Reset persistent state
    _persistent_grid = None
    _persistent_pos = None
    
    # Clear and set up display
    sys.stdout.write("\033[2J\033[H")
    sys.stdout.flush()
    
    # Initial render
    art = render_kv_fingerprint(None, width=60, height=12)
    for i, line in enumerate(art):
        sys.stdout.write(f"\033[{i+1};1H{line}")
    sys.stdout.write(f"\033[{len(art)+2};1H{generated}")
    sys.stdout.flush()
    
    with torch.no_grad():
        past_key_values = None
        
        for i in range(max_new):
            outputs = model(
                input_ids if past_key_values is None else input_ids[:, -1:],
                past_key_values=past_key_values,
                use_cache=True,
            )
            
            logits = outputs.logits[:, -1, :]
            past_key_values = outputs.past_key_values
            
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
            input_ids = torch.cat([input_ids, next_token], dim=-1)
            
            # Decode the full sequence
            generated = tokenizer.decode(input_ids[0], skip_special_tokens=True)
            
            # Update visual - accumulates
            art = render_kv_fingerprint(past_key_values, width=60, height=12)
            for j, line in enumerate(art):
                sys.stdout.write(f"\033[{j+1};1H{line}")
            
            # Update text (line 14)
            sys.stdout.write(f"\033[{len(art)+2};1H{generated}")
            sys.stdout.flush()
    
    sys.stdout.write("\033[?25h\n\n")
    sys.stdout.flush()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.stdout.write("\033[?25h\n")
        sys.stdout.flush()
