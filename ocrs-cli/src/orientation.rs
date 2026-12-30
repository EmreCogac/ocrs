use ocrs::{DimOrder, ImageSource, OcrEngine, TextItem};
use rten_tensor::prelude::*;
use rten_tensor::{NdTensor, NdTensorView};

/// Maximum number of text lines to recognize for each orientation.
///
/// A sample of the text is enough to determine the orientation, and is much
/// faster than recognizing all of it.
const MAX_LINES: usize = 10;

/// Minimum confidence for a character to count as evidence that an orientation
/// is correct.
const MIN_CONFIDENCE: f32 = 0.9;

/// Rotate an HWC image clockwise by a multiple of 90 degrees.
pub fn rotate_image(image: NdTensorView<u8, 3>, quarter_turns: u32) -> NdTensor<u8, 3> {
    let [height, width, chans] = image.shape();
    let [out_height, out_width] = if quarter_turns.is_multiple_of(2) {
        [height, width]
    } else {
        [width, height]
    };
    let mut data = Vec::with_capacity(height * width * chans);
    for y in 0..out_height {
        for x in 0..out_width {
            let [in_y, in_x] = match quarter_turns % 4 {
                0 => [y, x],
                1 => [height - 1 - x, y],
                2 => [height - 1 - y, width - 1 - x],
                _ => [x, width - 1 - y],
            };
            data.extend((0..chans).map(|chan| image[[in_y, in_x, chan]]));
        }
    }
    NdTensor::from_data([out_height, out_width, chans], data)
}

/// Return a score for how likely it is that text in an HWC image is upright.
fn orientation_score(engine: &OcrEngine, image: NdTensorView<u8, 3>) -> anyhow::Result<usize> {
    let input = engine.prepare_input(ImageSource::from_tensor(image, DimOrder::Hwc)?)?;
    let words = engine.detect_words(&input)?;
    let mut lines = engine.find_text_lines(&input, &words);

    // Choose the lines which are likely to contain the most text.
    lines.sort_by_cached_key(|words| {
        let area: f32 = words.iter().map(|word| word.area()).sum();
        std::cmp::Reverse(area as i64)
    });
    lines.truncate(MAX_LINES);

    let score = engine
        .recognize_text(&input, &lines)?
        .iter()
        .flatten()
        .flat_map(|line| line.chars())
        .filter(|c| c.char != ' ' && c.confidence.is_some_and(|c| c >= MIN_CONFIDENCE))
        .count();
    Ok(score)
}

/// Find the rotation which makes the text in an HWC image upright.
///
/// This tries to recognize a sample of the text in each orientation, and picks
/// the one where the most characters are recognized with high confidence.
///
/// Returns the number of clockwise 90 degree turns to apply to the image.
pub fn find_orientation(engine: &OcrEngine, image: NdTensorView<u8, 3>) -> anyhow::Result<u32> {
    let mut best = (0, orientation_score(engine, image)?);
    for quarter_turns in 1..4 {
        let rotated = rotate_image(image, quarter_turns);
        let score = orientation_score(engine, rotated.view())?;

        // Prefer the original orientation if there is a tie.
        if score > best.1 {
            best = (quarter_turns, score);
        }
    }
    Ok(best.0)
}

#[cfg(test)]
mod tests {
    use rten_tensor::prelude::*;
    use rten_tensor::NdTensor;

    use super::rotate_image;

    #[test]
    fn test_rotate_image() {
        // 2x3 image with one channel.
        let image = NdTensor::from_data([2, 3, 1], vec![1, 2, 3, 4, 5, 6]);

        let cases = [
            (0, [2, 3, 1], [1, 2, 3, 4, 5, 6]),
            (1, [3, 2, 1], [4, 1, 5, 2, 6, 3]),
            (2, [2, 3, 1], [6, 5, 4, 3, 2, 1]),
            (3, [3, 2, 1], [3, 6, 2, 5, 1, 4]),
        ];
        for (quarter_turns, shape, data) in cases {
            let rotated = rotate_image(image.view(), quarter_turns);
            assert_eq!(rotated.shape(), shape);
            assert_eq!(rotated.to_vec(), data);
        }

        // All channels of a pixel are moved together.
        let image = NdTensor::from_data([1, 2, 3], vec![1, 2, 3, 4, 5, 6]);
        let rotated = rotate_image(image.view(), 2);
        assert_eq!(rotated.to_vec(), [4, 5, 6, 1, 2, 3]);
    }
}
