// SPDX-License-Identifier: Apache-2.0

//! Per-utterance state for the causal speech decoder.

use super::{CausalConv1d, CausalTransConv1d, Tensor, Vocoder};

#[derive(Default)]
pub(super) struct AttentionHistory(Option<(Tensor, Tensor)>);

impl AttentionHistory {
    pub(super) fn append(&mut self, k: Tensor, v: Tensor, window: i64) -> (Tensor, Tensor) {
        let (k, v) = match self.0.take() {
            Some((pk, pv)) => (Tensor::cat(&[pk, k], 2), Tensor::cat(&[pv, v], 2)),
            None => (k, v),
        };
        let len = k.size()[2];
        let keep = if window > 0 { len.min(window - 1) } else { len };
        if keep > 0 {
            self.0 = Some((k.narrow(2, len - keep, keep), v.narrow(2, len - keep, keep)));
        }
        (k, v)
    }
}

// Save only the left context consumed by this stage. Every stage sees its
// own input rate, so even the highest-rate convolutions need short histories.
#[derive(Default)]
struct History(Option<Tensor>);

impl History {
    // A narrow view (even a contiguous one) keeps the full activation alive.
    // Copy only the context that will be consumed by the next batch.
    fn tail(x: &Tensor, left: i64) -> Tensor {
        let n = x.size()[2];
        if n <= left {
            return x.shallow_clone();
        }
        #[cfg(feature = "tch-backend")]
        {
            Tensor::from_tch(x.as_tch().narrow(2, n - left, left).copy())
        }
        #[cfg(feature = "mlx")]
        {
            let tail = x.index_select(2, &Tensor::arange(n - left, n, x.device()));
            // Compute the gather now so the lazy graph can release its
            // input. Starting it is enough; waiting for it here stalls the
            // GPU once per layer and made a batch a third slower.
            Tensor::start(&[&tail]);
            tail
        }
    }

    fn apply(
        &mut self,
        input: Tensor,
        left: i64,
        factor: i64,
        run: impl FnOnce(&Tensor) -> Tensor,
    ) -> Tensor {
        let count = input.size()[2] * factor;
        let x = match self.0.take() {
            Some(prev) => Tensor::cat(&[prev, input], 2),
            None => input,
        };
        if left > 0 {
            self.0 = Some(Self::tail(&x, left));
        }
        let y = run(&x);
        y.narrow(2, y.size()[2] - count, count)
    }

    fn conv(&mut self, x: Tensor, layer: &CausalConv1d) -> Tensor {
        debug_assert_eq!(layer.stride, 1);
        self.apply(x, layer.padding, 1, |x| layer.forward(x))
    }

    // A transposed convolution spreads each input over stride + right_pad
    // outputs. Later causal convolutions in this block need 'post' more.
    fn upsample(
        &mut self,
        x: Tensor,
        up: &CausalTransConv1d,
        post: i64,
        run: impl FnOnce(&Tensor) -> Tensor,
    ) -> Tensor {
        let left = (post + up.right_pad + up.stride - 1) / up.stride;
        self.apply(x, left, up.stride, run)
    }
}

pub(crate) struct VocoderStream<'a> {
    model: &'a Vocoder,
    position: i64,
    keys: Vec<AttentionHistory>,
    pre: History,
    up: Vec<History>,
    first: History,
    decoder: Vec<History>,
    last: History,
}

impl<'a> VocoderStream<'a> {
    pub(crate) fn new(model: &'a Vocoder) -> Self {
        Self {
            model,
            position: 0,
            keys: model
                .pre_transformer
                .layers
                .iter()
                .map(|_| AttentionHistory::default())
                .collect(),
            pre: History::default(),
            up: model
                .upsample_blocks
                .iter()
                .map(|_| History::default())
                .collect(),
            first: History::default(),
            decoder: model
                .decoder_blocks
                .iter()
                .map(|_| History::default())
                .collect(),
            last: History::default(),
        }
    }

    pub(crate) fn decode(&mut self, codes: &Tensor) -> Tensor {
        let m = self.model;
        let x = self.pre.conv(m.quantizer.decode(codes), &m.pre_conv);
        let mut x = m
            .pre_transformer
            .forward_cached(&x, self.position, Some(&mut self.keys));
        self.position += codes.size()[2];
        for ((up, block), history) in m.upsample_blocks.iter().zip(&mut self.up) {
            x = history.upsample(x, up, block.dwconv.padding, |x| {
                block.forward(&up.forward(x))
            });
        }
        x = self.first.conv(x, &m.decoder_first_conv);
        for (block, history) in m.decoder_blocks.iter().zip(&mut self.decoder) {
            let post = block
                .residual_units
                .iter()
                .map(|u| u.conv1.padding + u.conv2.padding)
                .sum();
            x = history.upsample(x, &block.trans_conv, post, |x| block.forward(x));
        }
        self.last
            .conv(m.final_snake.forward(&x), &m.final_conv)
            .clamp(-1., 1.)
            .squeeze_dim(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::Device;
    use crate::vocoder::{VocoderAttention, VocoderRotaryEmbedding};

    fn assert_close(a: Tensor, b: Tensor) {
        assert_eq!(a.size(), b.size());
        for (x, y) in a
            .contiguous()
            .to_vec_f32()
            .iter()
            .zip(b.contiguous().to_vec_f32())
        {
            assert!((x - y).abs() < 1e-5, "{x} vs {y}");
        }
    }

    #[test]
    fn convolution_history_owns_just_the_retained_tail() {
        Device::select("cpu").unwrap();
        let mut history = History::default();
        // A single-channel tail is already contiguous even when it aliases the batch.
        let input = Tensor::from_slice_f32(&[1., 2., 3., 4., 5.]).view(&[1, 1, 5]);
        history.apply(input.shallow_clone(), 2, 1, Tensor::shallow_clone);
        let tail = history.0.unwrap();
        assert_eq!(tail.size(), [1, 1, 2]);
        assert_eq!(tail.to_vec_f32(), [4., 5.]);
        #[cfg(feature = "tch-backend")]
        assert_ne!(
            tail.as_tch().data_ptr(),
            input.narrow(2, 3, 2).as_tch().data_ptr()
        );
    }

    #[test]
    fn causal_upsampling_with_dilation_preserves_chunk_boundaries() {
        Device::select("cpu").unwrap();
        let w = Tensor::from_slice_f32(&[1., 2., 3., 1., 2., 3.]).view(&[1, 1, 6]);
        let up = CausalTransConv1d::from_weights(w, None, 3);
        let w = Tensor::from_slice_f32(&[0.5, 1., 0.5]).view(&[1, 1, 3]);
        let conv = CausalConv1d::from_weights(w, None, 1, 4, 1);
        let x = Tensor::from_slice_f32(&[1., 2., 3., 4., 5., 6., 7., 8., 9.]).view(&[1, 1, 9]);
        let run = |x: &Tensor| conv.forward(&up.forward(x));
        let mut history = History::default();
        let chunks = [(0, 1), (1, 3), (4, 2), (6, 3)]
            .map(|(i, len)| history.upsample(x.narrow(2, i, len), &up, conv.padding, run));
        assert_close(Tensor::cat(&chunks, 2), run(&x));
    }

    #[test]
    fn cached_attention_matches_full_after_window_wraps() {
        Device::select("cpu").unwrap();
        let w = Tensor::from_slice_f32(&[1., 0., 0., 1.]).view(&[2, 2]);
        let attn = VocoderAttention::from_weights(w.clone(), w.clone(), w.clone(), w, 1, 2, 3);
        let x = Tensor::from_slice_f32(&(0..18).map(|i| i as f32 / 10.).collect::<Vec<_>>())
            .view(&[1, 9, 2]);
        let rope = VocoderRotaryEmbedding::new(2, 32, 10000., x.device());
        let (cos, sin) = rope.forward(9, x.device());
        let mut cache = AttentionHistory::default();
        let chunks = [(0, 1), (1, 4), (5, 3), (8, 1)].map(|(i, len)| {
            let (cos, sin) = rope.at(i, len, x.device());
            let y = attn.forward_cached(&x.narrow(1, i, len), &cos, &sin, Some(&mut cache));
            assert!(cache.0.as_ref().unwrap().0.size()[2] <= 2);
            y
        });
        assert_close(Tensor::cat(&chunks, 1), attn.forward(&x, &cos, &sin));
    }
}
