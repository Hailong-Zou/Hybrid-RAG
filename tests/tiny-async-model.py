import sys
import numpy as np
from gguf import GGUFWriter
out = sys.argv[1]
layers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
w=GGUFWriter(out,'llama')
w.add_name('hero-ring-lifecycle-fixture')
w.add_context_length(128); w.add_embedding_length(32); w.add_block_count(layers)
w.add_feed_forward_length(64); w.add_head_count(4); w.add_head_count_kv(4)
w.add_rope_dimension_count(8); w.add_layer_norm_rms_eps(1e-5)
w.add_tokenizer_model('llama'); w.add_token_list(['<unk>','<s>','</s>']+[f't{i}' for i in range(29)])
w.add_token_scores([0.0]*32); w.add_token_types([2,3,3]+[1]*29)
w.add_bos_token_id(1); w.add_eos_token_id(2); w.add_unk_token_id(0)
rng=np.random.default_rng(1234)
def tensor(name,shape,norm=False):
    a=np.ones(shape,dtype=np.float32) if norm else (rng.normal(size=shape)*.05).astype(np.float32)
    w.add_tensor(name,a)
tensor('token_embd.weight',(32,32)); tensor('output.weight',(32,32)); tensor('output_norm.weight',(32,),True)
for i in range(layers):
    for name in ['attn_norm','ffn_norm']:tensor(f'blk.{i}.{name}.weight',(32,),True)
    for name in ['attn_q','attn_k','attn_v','attn_output']:tensor(f'blk.{i}.{name}.weight',(32,32))
    for name in ['ffn_gate','ffn_up']:tensor(f'blk.{i}.{name}.weight',(64,32))
    tensor(f'blk.{i}.ffn_down.weight',(32,64))
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
