use core::f32;
use std::borrow::Cow;
use std::collections::HashMap;

use rayon::prelude::*;
use rten::{thread_pool, Dimension, FloatOperators};
use rten_imageproc::{
    bounding_rect, min_area_rect, BoundingRect, Line, Point, PointF, Polygon, Rect, RotatedRect,
    Vec2,
};
use rten_sequence::ctc::{CtcDecoder, CtcHypothesis, DecodeStep};
use rten_tensor::prelude::*;
use rten_tensor::{NdTensor, NdTensorView, NdTensorViewMut, Tensor};

use crate::errors::{ModelError, OcrError};
use crate::geom_util::{downwards_line, leftmost_edge, rightmost_edge};
use crate::model::Model;
use crate::preprocess::BLACK_VALUE;
use crate::text_items::{TextChar, TextLine};

/// Return a polygon which contains all the rects in `words`.
///
/// `words` is assumed to be a series of disjoint rectangles ordered from left
/// to right. The returned points are arranged in clockwise order starting from
/// the top-left point.
///
/// There are several ways to compute a polygon for a line. The simplest is
/// to use [min_area_rect] on the union of the line's points. However the result
/// will not tightly fit curved lines. This function returns a polygon which
/// closely follows the edges of individual words.
fn line_polygon(words: &[RotatedRect]) -> Vec<Point> {
    let mut polygon = Vec::new();

    let floor_point = |p: PointF| Point::from_yx(p.y as i32, p.x as i32);

    // Add points from top edges, in left-to-right order.
    for word_rect in words.iter() {
        let (left, right) = (
            downwards_line(leftmost_edge(word_rect)),
            downwards_line(rightmost_edge(word_rect)),
        );
        polygon.push(floor_point(left.start));
        polygon.push(floor_point(right.start));
    }

    // Add points from bottom edges, in right-to-left order.
    for word_rect in words.iter().rev() {
        let (left, right) = (
            downwards_line(leftmost_edge(word_rect)),
            downwards_line(rightmost_edge(word_rect)),
        );
        polygon.push(floor_point(right.end));
        polygon.push(floor_point(left.end));
    }

    polygon
}

/// Compute width to resize a text line image to, for a given height.
fn resized_line_width(orig_width: i32, orig_height: i32, height: i32) -> u32 {
    let min_width = 10.;

    // A larger maximum width avoids horizontally squashing long input lines,
    // affecting accuracy. However it also increases the processing time.
    //
    // The current value was chosen to be large enough to produce good results
    // on screenshots taken from the longest lines in English Wikipedia articles
    // (image size approx 1860x30, 150 characters).
    //
    // The widest image seen during training may be constrained to a shorter
    // value than this, but we rely on the model's ability to generalize to
    // longer sequences.
    let max_width = 2400.;

    let aspect_ratio = orig_width as f32 / orig_height as f32;
    (height as f32 * aspect_ratio).clamp(min_width, max_width) as u32
}

/// Minimum angle, in degrees, between a text line and the horizontal for the
/// line to be rectified before recognition.
///
/// The recognition model is trained with slightly rotated inputs and handles
/// them well. Skipping rectification for these avoids the loss of detail from
/// resampling the image.
const MIN_RECTIFY_ANGLE: f32 = 5.;

/// Maximum angle, in degrees, between a text line and the horizontal for the
/// line to be rectified before recognition.
///
/// For lines that are close to vertical, we can't tell from the shape alone
/// whether this is rotated text, and if so in which direction, or upright text
/// consisting of a few tall and narrow characters (eg. "I" or "/").
const MAX_RECTIFY_ANGLE: f32 = 60.;

/// Minimum ratio of length to height for a line to be rectified.
///
/// The orientation of shorter lines can't be determined reliably from the shape
/// of the line.
const MIN_RECTIFY_ASPECT_RATIO: f32 = 2.;

/// Rotation which makes a text line horizontal.
///
/// This maps between coordinates in the input image, and _rectified_
/// coordinates in which the text line is horizontal.
#[derive(Clone, Copy, Debug)]
struct LineRotation {
    /// Point that the image is rotated around.
    center: PointF,

    /// Unit vector for the direction of the text line in the input image.
    direction: Vec2,
}

impl LineRotation {
    /// Find the rotation needed to make a line of text horizontal.
    ///
    /// Returns `None` if the line does not need to be rotated, or if the
    /// orientation of the text is unclear.
    fn from_words(words: &[RotatedRect]) -> Option<LineRotation> {
        let corners: Vec<PointF> = words.iter().flat_map(|word| word.corners()).collect();
        let line_rect = min_area_rect(&corners)?;

        let (length, height, direction) = if line_rect.width() >= line_rect.height() {
            (
                line_rect.width(),
                line_rect.height(),
                line_rect.up_axis().perpendicular(),
            )
        } else {
            (line_rect.height(), line_rect.width(), line_rect.up_axis())
        };

        if length < height * MIN_RECTIFY_ASPECT_RATIO {
            return None;
        }

        // Assume text reads from left to right.
        let direction = if direction.x < 0. {
            Vec2::from_yx(-direction.y, -direction.x)
        } else {
            direction
        };

        let angle = direction.y.atan2(direction.x).to_degrees().abs();
        (MIN_RECTIFY_ANGLE..=MAX_RECTIFY_ANGLE)
            .contains(&angle)
            .then_some(LineRotation {
                center: line_rect.center(),
                direction,
            })
    }

    /// Map a point from image coordinates to rectified coordinates.
    fn rectify_point(&self, point: PointF) -> PointF {
        let Vec2 { x: cos, y: sin } = self.direction;
        let (dy, dx) = (point.y - self.center.y, point.x - self.center.x);
        Point::from_yx(
            self.center.y - sin * dx + cos * dy,
            self.center.x + cos * dx + sin * dy,
        )
    }

    /// Map a point from rectified coordinates to image coordinates.
    fn unrectify_point(&self, point: PointF) -> PointF {
        let Vec2 { x: cos, y: sin } = self.direction;
        let (dy, dx) = (point.y - self.center.y, point.x - self.center.x);
        Point::from_yx(
            self.center.y + sin * dx + cos * dy,
            self.center.x + cos * dx - sin * dy,
        )
    }

    /// Map a rect from image coordinates to rectified coordinates.
    fn rectify_rect(&self, rect: &RotatedRect) -> RotatedRect {
        let center = self.rectify_point(rect.center());
        let up = rect.up_axis();
        let up_end = self.rectify_point(Point::from_yx(
            rect.center().y + up.y,
            rect.center().x + up.x,
        ));
        let up = Vec2::from_yx(up_end.y - center.y, up_end.x - center.x);
        RotatedRect::new(center, up, rect.width(), rect.height())
    }

    /// Return the bounding box, in image coordinates, of a rect in rectified
    /// coordinates.
    fn unrectify_bounding_rect(&self, rect: Rect) -> Rect {
        let corners = rect.to_f32().corners().map(|p| self.unrectify_point(p));
        Polygon::new(corners)
            .bounding_rect()
            .integral_bounding_rect()
    }
}

/// Details about a text line needed to prepare the input to the text
/// recognition model.
#[derive(Clone)]
struct TextRecLine {
    /// Index of this line in the list of lines found in the image.
    index: usize,

    /// Rotation to apply to the image to make this line horizontal.
    rotation: Option<LineRotation>,

    /// Region of the image containing this line.
    ///
    /// If `rotation` is set this is in rectified coordinates, otherwise it is
    /// in image coordinates.
    region: Polygon,

    /// Width to resize this line to.
    resized_width: u32,
}

impl TextRecLine {
    /// Create a line from the rects of its words.
    ///
    /// `height` is the height that the line will be resized to.
    fn new(index: usize, words: &[RotatedRect], height: u32) -> TextRecLine {
        let rotation = LineRotation::from_words(words);
        let words: Cow<[RotatedRect]> = match rotation {
            Some(rotation) => words.iter().map(|w| rotation.rectify_rect(w)).collect(),
            None => words.into(),
        };
        let line_rect = bounding_rect(words.iter())
            .expect("line has no words")
            .integral_bounding_rect();
        TextRecLine {
            index,
            rotation,
            region: Polygon::new(line_polygon(&words)),
            resized_width: resized_line_width(line_rect.width(), line_rect.height(), height as i32),
        }
    }
}

/// Return the value of `image` at `point`, using bilinear interpolation between
/// the centers of the nearest pixels.
///
/// Returns `None` if the point is outside the image.
fn sample_bilinear(image: NdTensorView<f32, 2>, point: PointF) -> Option<f32> {
    let [height, width] = image.shape();
    if !(0. ..height as f32).contains(&point.y) || !(0. ..width as f32).contains(&point.x) {
        return None;
    }

    // Get coordinates of top-left pixel and weight for bottom/right pixel.
    let split = |coord: f32, size: usize| {
        let coord = (coord - 0.5).clamp(0., (size - 1) as f32);
        (coord as usize, coord.fract())
    };
    let (y, y_weight) = split(point.y, height);
    let (x, x_weight) = split(point.x, width);
    let (next_y, next_x) = ((y + 1).min(height - 1), (x + 1).min(width - 1));

    let lerp = |a: f32, b: f32, weight: f32| a + (b - a) * weight;
    let top = lerp(image[[y, x]], image[[y, next_x]], x_weight);
    let bottom = lerp(image[[next_y, x]], image[[next_y, next_x]], x_weight);
    Some(lerp(top, bottom, y_weight))
}

fn prepare_text_line(
    image: NdTensorView<f32, 3>,
    page_rect: Rect,
    line: &TextRecLine,
    output_height: usize,
) -> NdTensor<f32, 2> {
    let TextRecLine {
        region: line_region,
        rotation,
        resized_width,
        ..
    } = line;

    // Page rect adjusted to only contain coordinates that are valid for
    // indexing into the input image.
    let page_index_rect = page_rect.adjust_tlbr(0, 0, -1, -1);

    let grey_chan = image.slice([0]);

    let line_rect = line_region.bounding_rect();
    let mut line_img = NdTensor::full(
        [line_rect.height() as usize, line_rect.width() as usize],
        BLACK_VALUE,
    );

    for in_p in line_region.fill_iter() {
        let out_p = Point::from_yx(in_p.y - line_rect.top(), in_p.x - line_rect.left());

        if let Some(rotation) = rotation {
            let rectified_center = Point::from_yx(in_p.y as f32 + 0.5, in_p.x as f32 + 0.5);
            let image_point = rotation.unrectify_point(rectified_center);
            if let (Some(out_pixel), Some(value)) = (
                line_img.get_mut([out_p.y as usize, out_p.x as usize]),
                sample_bilinear(grey_chan, image_point),
            ) {
                *out_pixel = value;
            }
            continue;
        }

        if !page_index_rect.contains_point(in_p) || !page_index_rect.contains_point(out_p) {
            continue;
        }
        line_img[[out_p.y as usize, out_p.x as usize]] =
            grey_chan[[in_p.y as usize, in_p.x as usize]];
    }

    let resized_line_img = line_img
        .reshaped([1, 1, line_img.size(0), line_img.size(1)])
        .resize_image([output_height, *resized_width as usize])
        .unwrap();

    let out_shape = [resized_line_img.size(2), resized_line_img.size(3)];
    resized_line_img.into_shape(out_shape)
}

/// Prepare an NCHW tensor containing a batch of text line images, for input
/// into the text recognition model.
///
/// For each line in `lines`, the line region is extracted from `image`, resized
/// to a fixed `output_height` and a line-specific width, then copied to the
/// output tensor. Lines in the batch can have different widths, so the output
/// is padded on the right side to a common width of `output_width`.
fn prepare_text_line_batch(
    image: &NdTensorView<f32, 3>,
    lines: &[TextRecLine],
    page_rect: Rect,
    output_height: usize,
    output_width: usize,
) -> NdTensor<f32, 4> {
    let mut output = NdTensor::full([lines.len(), 1, output_height, output_width], BLACK_VALUE);

    for (group_line_index, line) in lines.iter().enumerate() {
        let resized_line_img = prepare_text_line(image.view(), page_rect, line, output_height);
        output
            .slice_mut((group_line_index, 0, .., ..(line.resized_width as usize)))
            .copy_from(&resized_line_img);
    }

    output
}

/// Return the bounding rectangle of the slice of a polygon with X coordinates
/// between `min_x` and `max_x` inclusive.
fn polygon_slice_bounding_rect(
    poly: Polygon<i32, &[Point]>,
    min_x: i32,
    max_x: i32,
) -> Option<Rect> {
    poly.edges()
        .filter_map(|e| {
            let e = e.rightwards();

            // Filter out edges that don't overlap [min_x, max_x].
            if (e.start.x < min_x && e.end.x < min_x) || (e.start.x > max_x && e.end.x > max_x) {
                return None;
            }

            // Truncate edge to [min_x, max_x].
            let trunc_edge_start = e
                .to_f32()
                .y_for_x(min_x as f32)
                .map_or(e.start, |y| Point::from_yx(y.round() as i32, min_x));

            let trunc_edge_end = e
                .to_f32()
                .y_for_x(max_x as f32)
                .map_or(e.end, |y| Point::from_yx(y.round() as i32, max_x));

            Some(Line::from_endpoints(trunc_edge_start, trunc_edge_end))
        })
        .fold(None, |bounding_rect, e| {
            let edge_br = e.bounding_rect();
            bounding_rect.map(|br| br.union(edge_br)).or(Some(edge_br))
        })
}

/// Method used to decode sequence model outputs to a sequence of labels.
///
/// See [CtcDecoder] for more details.
#[derive(Copy, Clone, Default)]
pub enum DecodeMethod {
    #[default]
    Greedy,
    BeamSearch {
        width: u32,
    },
}

#[derive(Clone, Default)]
pub struct RecognitionOpt<'a> {
    pub debug: bool,

    /// Method used to decode character sequence outputs to character values.
    pub decode_method: DecodeMethod,

    pub alphabet: &'a str,

    pub excluded_char_labels: Option<&'a [usize]>,
}

/// Input and output from recognition for a single text line.
struct LineRecResult {
    /// Input to the recognition model.
    line: TextRecLine,

    /// Length of input sequences to recognition model, padded so that all
    /// lines in batch have the same length.
    rec_input_len: usize,

    /// Length of output sequences from recognition model, used as input to
    /// CTC decoding.
    ctc_input_len: usize,

    /// Output label sequence produced by CTC decoding.
    ctc_output: CtcHypothesis,

    /// Probability of each step in `ctc_output`, if the decoding method
    /// provides one.
    step_probs: Option<Vec<f32>>,
}

/// Return the probability of each step in the output of greedy CTC decoding.
///
/// `log_probs` is the `(seq, label)` matrix of log probabilities that was
/// decoded to produce `steps`.
///
/// The model can predict the same character at several consecutive positions,
/// which CTC decoding merges into one step. The position of the step is that of
/// the first prediction, where the model is often less certain because it has
/// only seen the edge of the character. Hence this uses the highest probability
/// of the label between the start of one step and the next.
fn greedy_step_probs(log_probs: NdTensorView<f32, 2>, steps: &[DecodeStep]) -> Vec<f32> {
    steps
        .iter()
        .enumerate()
        .map(|(i, step)| {
            let end = steps
                .get(i + 1)
                .map_or(log_probs.size(0), |next| next.pos as usize);
            (step.pos as usize..end)
                .map(|pos| log_probs[[pos, step.label as usize]])
                .max_by(|a, b| a.total_cmp(b))
                // Rounding errors can produce values slightly above 1.
                .map_or(0., |log_prob| log_prob.exp().min(1.))
        })
        .collect()
}

/// Combine information from the input and output of text line recognition
/// to produce [TextLine]s containing character sequences and bounding boxes
/// for each line.
///
/// Entries in the result may be `None` if no text was recognized for a line.
fn text_lines_from_recognition_results(
    results: &[LineRecResult],
    alphabet: &str,
) -> Vec<Option<TextLine>> {
    results
        .iter()
        .map(|result| {
            let line_rect = result.line.region.bounding_rect();
            let x_scale_factor = (line_rect.width() as f32) / (result.line.resized_width as f32);
            // Calculate how much the recognition model downscales the image
            // width. We assume this will be an integer factor, or close to it
            // if the input width is not an exact multiple of the downscaling
            // factor.
            let downsample_factor =
                (result.rec_input_len as f32 / result.ctc_input_len as f32).round() as u32;

            let steps = result.ctc_output.steps();
            let text_line: Vec<TextChar> = steps
                .iter()
                .enumerate()
                .filter_map(|(i, step)| {
                    // X coord range of character in line recognition input image.
                    let start_x = step.pos * downsample_factor;
                    let end_x = if let Some(next_step) = steps.get(i + 1) {
                        next_step.pos * downsample_factor
                    } else {
                        result.line.resized_width
                    };

                    // Map X coords to the coordinate space of the line region.
                    let [start_x, end_x] = [start_x, end_x]
                        .map(|x| line_rect.left() + (x as f32 * x_scale_factor) as i32);

                    // Since the recognition input is padded, it is possible to
                    // get predicted characters in the output with positions
                    // that correspond to the padding region, and thus are
                    // outside the bounds of the original line. Ignore these.
                    if start_x >= line_rect.right() {
                        return None;
                    }

                    let char = alphabet
                        .chars()
                        // Index `0` is reserved for blank character and `i + 1` is used as training
                        // label for character at index `i` of `alphabet` string.  Here we're
                        // subtracting 1 to get the actual index from the output label
                        //
                        // See https://github.com/robertknight/ocrs-models/blob/3d98fc655d6fd4acddc06e7f5d60a55b55748a48/ocrs_models/datasets/util.py#L113
                        .nth((step.label - 1) as usize)
                        .unwrap_or('?');

                    let rect =
                        polygon_slice_bounding_rect(result.line.region.borrow(), start_x, end_x)
                            .expect("invalid X coords");

                    // Map rect to image coordinates.
                    let rect = result
                        .line
                        .rotation
                        .map_or(rect, |rotation| rotation.unrectify_bounding_rect(rect));

                    Some(TextChar {
                        char,
                        rect,
                        confidence: result.step_probs.as_ref().map(|probs| probs[i]),
                    })
                })
                .collect();

            if text_line.is_empty() {
                None
            } else {
                Some(TextLine::new(text_line))
            }
        })
        .collect()
}

/// Extracts character sequences and coordinates from text lines detected in
/// an image.
pub struct TextRecognizer {
    model: Box<dyn Model + Send + Sync>,
    input_shape: Vec<Dimension>,
}

impl TextRecognizer {
    /// Initialize a text recognizer from a trained RTen model. Fails if the
    /// model does not have the expected inputs or outputs.
    pub fn from_model(
        model: impl Model + Send + Sync + 'static,
    ) -> Result<TextRecognizer, OcrError> {
        let input_shape = model.input_shape()?;
        Ok(TextRecognizer {
            model: Box::new(model),
            input_shape,
        })
    }

    /// Return the expected height of input line images.
    fn input_height(&self) -> u32 {
        match self.input_shape[2] {
            Dimension::Fixed(size) => size.try_into().unwrap(),
            Dimension::Symbolic(_) => 50,
        }
    }

    /// Run text recognition on an NCHW batch of text line images, and return
    /// a `[batch, seq, label]` tensor of class probabilities.
    fn run(&self, input: NdTensor<f32, 4>) -> Result<NdTensor<f32, 3>, ModelError> {
        let input: Tensor<f32> = input.into();
        let output = self.model.run(input.view(), None)?;

        let output_ndim = output.ndim();
        let mut rec_sequence: NdTensor<f32, 3> = output.try_into().map_err(|_| {
            ModelError::WrongOutput(format!(
                "expected recognition output to have 3 dims but it has {}",
                output_ndim
            ))
        })?;

        // Transpose from [seq, batch, class] => [batch, seq, class]
        rec_sequence.permute([1, 0, 2]);

        Ok(rec_sequence)
    }

    /// Prepare a text line for input into the recognition model.
    ///
    /// This method exists for model debugging purposes to expose the
    /// preprocessing that [TextRecognizer::recognize_text_lines] does.
    pub fn prepare_input(
        &self,
        image: NdTensorView<f32, 3>,
        line: &[RotatedRect],
    ) -> NdTensor<f32, 2> {
        // These lines should match corresponding code in
        // `recognize_text_lines`.
        let [_, img_height, img_width] = image.shape();
        let page_rect = Rect::from_hw(img_height as i32, img_width as i32);

        let rec_img_height = self.input_height();
        let line = TextRecLine::new(0 /* index */, line, rec_img_height);

        prepare_text_line(image, page_rect, &line, rec_img_height as usize)
    }

    /// Recognize text lines in an image.
    ///
    /// `image` is a CHW greyscale image with values in the range `ZERO_VALUE` to
    /// `ZERO_VALUE + 1`. `lines` is a list of detected text lines, where each line
    /// is a sequence of word rects. `model` is a recognition model which accepts an
    /// NCHW tensor of greyscale line images and outputs a `[sequence, batch, label]`
    /// tensor of log probabilities of character classes, which must be converted to
    /// a character sequence using CTC decoding.
    ///
    /// Entries in the result can be `None` if no text was found in a line.
    pub fn recognize_text_lines(
        &self,
        image: NdTensorView<f32, 3>,
        lines: &[Vec<RotatedRect>],
        opts: RecognitionOpt,
    ) -> Result<Vec<Option<TextLine>>, OcrError> {
        let RecognitionOpt {
            debug,
            decode_method,
            alphabet,
            excluded_char_labels,
        } = opts;

        let [_, img_height, img_width] = image.shape();
        let page_rect = Rect::from_hw(img_height as i32, img_width as i32);

        // Group lines into batches which will have similar widths after resizing
        // to a fixed height.
        //
        // It is more efficient to run recognition on multiple lines at once, but
        // all line images in a batch must be padded to an equal length. Some
        // computation is wasted on shorter lines in the batch. Choosing batches
        // such that all line images have a similar width reduces this wastage.
        // There is a trade-off between maximizing the batch size and minimizing
        // the variance in width of images in the batch.
        let rec_img_height = self.input_height();
        let mut line_groups: HashMap<i32, Vec<TextRecLine>> = HashMap::new();
        for (line_index, word_rects) in lines.iter().enumerate() {
            let line = TextRecLine::new(line_index, word_rects, rec_img_height);
            let group_width = line.resized_width.next_multiple_of(50);
            line_groups
                .entry(group_width as i32)
                .or_default()
                .push(line);
        }

        // Split large line groups up into smaller batches that can be processed
        // in parallel.
        let max_lines_per_group = 20;
        let line_groups: Vec<(i32, Vec<TextRecLine>)> = line_groups
            .into_iter()
            .flat_map(|(group_width, lines)| {
                lines
                    .chunks(max_lines_per_group)
                    .map(|chunk| (group_width, chunk.to_vec()))
                    .collect::<Vec<_>>()
            })
            .collect();

        let alphabet_len = alphabet.chars().count();

        // Run text recognition on batches of lines.
        let batch_rec_results: Result<Vec<Vec<LineRecResult>>, ModelError> =
            thread_pool().run(|| {
                line_groups
                    .into_par_iter()
                    .map(|(group_width, lines)| {
                        if debug {
                            println!(
                                "Processing group of {} lines of width {}",
                                lines.len(),
                                group_width,
                            );
                        }

                        let rec_input = prepare_text_line_batch(
                            &image,
                            &lines,
                            page_rect,
                            rec_img_height as usize,
                            group_width as usize,
                        );

                        let mut rec_output = self.run(rec_input)?;

                        if alphabet_len + 1 != rec_output.size(2) {
                            // The model has one class per character, plus one
                            // for the CTC blank.
                            return Err(ModelError::WrongOutput(format!(
                                "recognition model requires an alphabet with {} characters, but it has {}",
                                rec_output.size(2).saturating_sub(1),
                                alphabet_len
                            )));
                        }

                        let ctc_input_len = rec_output.shape()[1];

                        // Apply CTC decoding to get the label sequence for each line.
                        let line_rec_results = lines
                            .into_iter()
                            .enumerate()
                            .map(|(group_line_index, line)| {
                                let decoder = CtcDecoder::new();

                                let mut input_seq_slice = rec_output.slice_mut([group_line_index]);
                                let input_seq = Self::filter_excluded_char_labels(
                                    excluded_char_labels,
                                    &mut input_seq_slice,
                                );

                                let (ctc_output, step_probs) = match decode_method {
                                    DecodeMethod::Greedy => {
                                        let output = decoder.decode_greedy(input_seq);
                                        let probs = greedy_step_probs(input_seq, output.steps());
                                        (output, Some(probs))
                                    }
                                    DecodeMethod::BeamSearch { width } => {
                                        (decoder.decode_beam(input_seq, width), None)
                                    }
                                };
                                LineRecResult {
                                    line,
                                    rec_input_len: group_width as usize,
                                    ctc_input_len,
                                    ctc_output,
                                    step_probs,
                                }
                            })
                            .collect::<Vec<_>>();

                        Ok(line_rec_results)
                    })
                    .collect()
            });

        let mut line_rec_results: Vec<LineRecResult> =
            batch_rec_results?.into_iter().flatten().collect();

        // The recognition outputs are in a different order than the inputs due to
        // batching and parallel processing. Re-sort them into input order.
        line_rec_results.sort_by_key(|result| result.line.index);

        let text_lines = text_lines_from_recognition_results(&line_rec_results, alphabet);

        Ok(text_lines)
    }

    /// Post-process recognition model outputs to filter excluded characters.
    ///
    /// `input_seq_slice` is a (seq, char_prob) matrix of log probabilities for
    /// characters. `excluded_char_labels` specifies indices of characters that
    /// should be excluded, by setting the log probability to -Inf.
    fn filter_excluded_char_labels<'a>(
        excluded_char_labels: Option<&[usize]>,
        input_seq_slice: &'a mut NdTensorViewMut<'_, f32, 2>,
    ) -> NdTensorView<'a, f32, 2> {
        if let Some(excluded_char_labels) = excluded_char_labels {
            for row in 0..input_seq_slice.size(0) {
                for &excluded_char_label in excluded_char_labels.iter() {
                    // Setting the output value of excluded char to -Inf causes the
                    // `decode_method` to favour chars other than the excluded char.
                    (*input_seq_slice)[[row, excluded_char_label]] = f32::NEG_INFINITY;
                }
            }
        }
        input_seq_slice.view()
    }
}

#[cfg(test)]
mod tests {
    use rten_imageproc::{BoundingRect, Point, PointF, Polygon, Rect, RotatedRect, Vec2};
    use rten_sequence::ctc::CtcDecoder;
    use rten_tensor::prelude::*;
    use rten_tensor::NdTensor;

    use crate::preprocess::BLACK_VALUE;

    use super::{
        greedy_step_probs, line_polygon, prepare_text_line, sample_bilinear, LineRotation,
        TextRecLine,
    };

    /// Create the rects for a line of text which has been rotated clockwise by
    /// `angle` degrees around `center`.
    fn gen_rotated_line(center: PointF, angle: f32, n_words: i32) -> Vec<RotatedRect> {
        let (sin, cos) = angle.to_radians().sin_cos();
        let (word_width, word_height, word_spacing) = (50., 20., 60.);
        (0..n_words)
            .map(|i| {
                let offset = (i as f32 - (n_words - 1) as f32 / 2.) * word_spacing;
                let word_center = Point::from_yx(center.y + sin * offset, center.x + cos * offset);
                let up = Vec2::from_yx(-cos, sin);
                RotatedRect::new(word_center, up, word_width, word_height)
            })
            .collect()
    }

    #[test]
    fn test_line_rotation_from_words() {
        let center = Point::from_yx(200., 200.);

        // Lines which should be rectified.
        for angle in [-45., -20., -10., 10., 20., 45.] {
            for n_words in [1, 3] {
                let words = gen_rotated_line(center, angle, n_words);
                let rotation = LineRotation::from_words(&words).unwrap();

                // Check that words are horizontal and ordered from left to
                // right after rectification.
                let rects: Vec<_> = words.iter().map(|w| rotation.rectify_rect(w)).collect();
                for rect in &rects {
                    let bounds = rect.bounding_rect();
                    assert!((bounds.width() - 50.).abs() < 0.1);
                    assert!((bounds.height() - 20.).abs() < 0.1);
                    assert!((bounds.center().y - rects[0].center().y).abs() < 0.1);
                }
                assert!(rects.is_sorted_by_key(|r| r.center().x));

                let point = Point::from_yx(12., 34.);
                let mapped = rotation.unrectify_point(rotation.rectify_point(point));
                assert!(point.distance(mapped) < 0.01);
            }
        }

        // Lines which are close to horizontal or vertical.
        for angle in [-90., -80., -2., 0., 2., 80., 90.] {
            let words = gen_rotated_line(center, angle, 3);
            assert!(LineRotation::from_words(&words).is_none());
        }

        // Line which is too short to determine the orientation.
        let up = Vec2::from_yx(-1., 0.5);
        let word = RotatedRect::new(center, up, 25., 20.);
        assert!(LineRotation::from_words(&[word]).is_none());
    }

    #[test]
    fn test_prepare_rotated_text_line() {
        // Create an image where the left half of a rotated line is grey, the
        // right half is white and everything else is black.
        let words = gen_rotated_line(Point::from_yx(100., 100.), 30., 2);
        let mut image = NdTensor::full([1, 200, 200], BLACK_VALUE);
        for (word, color) in words.iter().zip([0., 0.5]) {
            // Expand words to fill the space between them.
            let word = word.expanded(10., 10.);
            for y in 0..200 {
                for x in 0..200 {
                    if word.contains(Point::from_yx(y as f32 + 0.5, x as f32 + 0.5)) {
                        image[[0, y, x]] = color;
                    }
                }
            }
        }

        let height = 64;
        let page_rect = Rect::from_hw(200, 200);
        let line = TextRecLine::new(0, &words, height);
        let line_img = prepare_text_line(image.view(), page_rect, &line, height as usize);

        // The extracted image should have the dimensions of the un-rotated line.
        let [out_height, out_width] = line_img.shape();
        assert_eq!(out_height, height as usize);
        let aspect_ratio = out_width as f32 / out_height as f32;
        assert!((aspect_ratio - 110. / 20.).abs() < 0.5);

        // It should contain just the two halves of the line. Ignore pixels near
        // the edges, which are affected by interpolation.
        let margin = 6;
        for y in margin..out_height - margin {
            for x in margin..out_width - margin {
                let expected = if x < out_width / 2 - margin {
                    0.
                } else if x > out_width / 2 + margin {
                    0.5
                } else {
                    continue;
                };
                let actual = line_img[[y, x]];
                assert!((actual - expected).abs() < 0.05, "wrong value at {y}, {x}");
            }
        }
    }

    #[test]
    fn test_sample_bilinear() {
        let image = NdTensor::from([[0., 1.], [2., 3.]]);
        let sample = |y, x| sample_bilinear(image.view(), Point::from_yx(y, x));

        // Pixel centers
        assert_eq!(sample(0.5, 0.5), Some(0.));
        assert_eq!(sample(1.5, 1.5), Some(3.));

        // Between pixels
        assert_eq!(sample(0.5, 1.0), Some(0.5));
        assert_eq!(sample(1.0, 1.0), Some(1.5));

        // Edges of image
        assert_eq!(sample(0., 0.), Some(0.));
        assert_eq!(sample(1.9, 1.9), Some(3.));

        // Outside image
        assert_eq!(sample(-0.1, 0.), None);
        assert_eq!(sample(0., 2.), None);
    }

    #[test]
    fn test_greedy_step_probs() {
        // (seq, label) probabilities, where label 0 is the CTC blank. This
        // decodes to labels [1, 2, 2].
        let probs = NdTensor::from([
            [0.4, 0.6, 0.0],
            [0.1, 0.9, 0.0],
            [0.2, 0.0, 0.8],
            [1.0, 0.0, 0.0],
            [0.3, 0.0, 0.7],
            [0.5, 0.1, 0.4],
        ]);
        let log_probs = probs.map(|p: &f32| p.ln());
        let output = CtcDecoder::new().decode_greedy(log_probs.view());
        let labels: Vec<_> = output.steps().iter().map(|step| step.label).collect();
        assert_eq!(labels, [1, 2, 2]);

        let step_probs = greedy_step_probs(log_probs.view(), output.steps());

        // The first label is predicted at two positions. The highest
        // probability should be used.
        let expected = [0.9, 0.8, 0.7];
        assert_eq!(step_probs.len(), expected.len());
        for (actual, expected) in step_probs.into_iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn test_line_polygon() {
        let words: Vec<RotatedRect> = (0..5)
            .map(|i| {
                let center = Point::from_yx(10., i as f32 * 20.);
                let width = 10.;
                let height = 5.;

                // Vary the orientation of words. The output of `line_polygon`
                // should be invariant to different orientations of a RotatedRect
                // that cover the same pixels.
                let up = Vec2::from_yx(if i % 2 == 0 { -1. } else { 1. }, 0.);
                RotatedRect::new(center, up, width, height)
            })
            .collect();
        let poly = Polygon::new(line_polygon(&words));

        assert!(poly.is_simple());
        for word in words {
            let center = word.bounding_rect().center();
            assert!(poly.contains_pixel(Point::from_yx(
                center.y.round() as i32,
                center.x.round() as i32
            )));
        }
    }
}
