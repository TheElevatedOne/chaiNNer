//! chaiNNer's look: the Chakra UI dark palette (`src/renderer/colors.scss`),
//! category and type colours. Everything is painted by egui, so it looks the
//! same on every platform.

use egui::{Color32, CornerRadius, FontFamily, FontId, Stroke, TextStyle, Visuals};

pub const fn hex(c: u32) -> Color32 {
    Color32::from_rgb((c >> 16) as u8, (c >> 8) as u8, c as u8)
}

// Chakra gray scale ("default" theme)
pub const G000: Color32 = hex(0xffffff);
pub const G100: Color32 = hex(0xedf2f7);
pub const G200: Color32 = hex(0xe2e8f0);
pub const G300: Color32 = hex(0xcbd5e0);
pub const G400: Color32 = hex(0xa0aec0);
pub const G500: Color32 = hex(0x718096);
pub const G600: Color32 = hex(0x4a5568);
pub const G650: Color32 = hex(0x3b4558);
pub const G700: Color32 = hex(0x2d3748);
pub const G750: Color32 = hex(0x232b3a);
pub const G800: Color32 = hex(0x1a202c);
pub const G850: Color32 = hex(0x181d27);
pub const G900: Color32 = hex(0x171923);

pub const BLUE: Color32 = hex(0x3182ce);
pub const BLUE300: Color32 = hex(0x63b3ed);
pub const GREEN: Color32 = hex(0x38a169);
pub const YELLOW: Color32 = hex(0xd69e2e);
pub const RED: Color32 = hex(0xe53e3e);
pub const RED600: Color32 = hex(0xc53030);

// semantic colours (colors.scss, dark)
pub const WINDOW_BG: Color32 = G900;
pub const HEADER_BG: Color32 = G800;
pub const EDITOR_BG: Color32 = G800;
pub const SELECTOR_BG: Color32 = G800;
pub const NODE_BG: Color32 = G750;
pub const NODE_BORDER: Color32 = G800;
pub const NODE_ICON: Color32 = G200;
pub const NODE_FOOTER_BG: Color32 = G800;
pub const NODE_TIMER_FG: Color32 = G600;
pub const TAG_BG: Color32 = G750;
pub const TAG_FG: Color32 = G300;
pub const CONNECTION: Color32 = G900;
pub const SELECTOR_NODE_BG: Color32 = G700;
pub const SELECTOR_HOVER: Color32 = G600;
pub const CONTROLS_BG: Color32 = G650;
pub const DOTS: Color32 = hex(0x2f3848);

pub const RADIUS: u8 = 8;

pub fn parse_color(c: &str) -> Color32 {
    let c = c.trim_start_matches('#');
    let v = |i: usize| u8::from_str_radix(c.get(i..i + 2).unwrap_or("80"), 16).unwrap_or(128);
    if c.len() == 3 {
        let d = |i: usize| u8::from_str_radix(&c[i..i + 1].repeat(2), 16).unwrap_or(128);
        return Color32::from_rgb(d(0), d(1), d(2));
    }
    Color32::from_rgb(v(0), v(2), v(4))
}

pub fn apply(ctx: &egui::Context) {
    let mut v = Visuals::dark();
    v.panel_fill = HEADER_BG;
    v.window_fill = G800;
    v.extreme_bg_color = G900;
    v.faint_bg_color = G750;
    v.window_stroke = Stroke::new(1.0, G700);
    v.window_corner_radius = CornerRadius::same(RADIUS);
    v.menu_corner_radius = CornerRadius::same(6);
    v.selection.bg_fill = BLUE.linear_multiply(0.6);
    v.selection.stroke = Stroke::new(1.0, G100);
    v.hyperlink_color = BLUE300;
    v.override_text_color = None;
    let w = &mut v.widgets;
    let r = CornerRadius::same(6);
    w.noninteractive.bg_fill = G800;
    w.noninteractive.weak_bg_fill = G800;
    w.noninteractive.bg_stroke = Stroke::new(1.0, G700);
    w.noninteractive.fg_stroke = Stroke::new(1.0, G200);
    w.noninteractive.corner_radius = r;
    w.inactive.bg_fill = G700;
    w.inactive.weak_bg_fill = G700;
    w.inactive.bg_stroke = Stroke::NONE;
    w.inactive.fg_stroke = Stroke::new(1.0, G200);
    w.inactive.corner_radius = r;
    w.hovered.bg_fill = G600;
    w.hovered.weak_bg_fill = G600;
    w.hovered.bg_stroke = Stroke::new(1.0, G500);
    w.hovered.fg_stroke = Stroke::new(1.5, G100);
    w.hovered.corner_radius = r;
    w.active.bg_fill = G500;
    w.active.weak_bg_fill = G500;
    w.active.bg_stroke = Stroke::new(1.0, G400);
    w.active.fg_stroke = Stroke::new(2.0, G000);
    w.active.corner_radius = r;
    w.open.bg_fill = G700;
    w.open.weak_bg_fill = G700;
    w.open.corner_radius = r;
    ctx.set_visuals_of(egui::Theme::Dark, v);
    ctx.set_theme(egui::Theme::Dark);
    ctx.global_style_mut(|s| {
        s.text_styles.insert(TextStyle::Body, FontId::new(13.0, FontFamily::Proportional));
        s.text_styles.insert(TextStyle::Button, FontId::new(13.0, FontFamily::Proportional));
        s.text_styles.insert(TextStyle::Small, FontId::new(11.0, FontFamily::Proportional));
        s.text_styles.insert(TextStyle::Heading, FontId::new(18.0, FontFamily::Proportional));
        s.spacing.item_spacing = egui::vec2(6.0, 4.0);
        s.spacing.button_padding = egui::vec2(8.0, 3.0);
        s.spacing.interact_size.y = 22.0;
        s.interaction.tooltip_delay = 0.4;
    });
}

/// Glyph for a react-icons name sent by the backend (rendered with egui's
/// built-in emoji/icon fonts).
pub fn icon(react: &str) -> &'static str {
    match react {
        "BsFillImageFill" | "BsImages" | "BsBadgeHd" | "MdOutlinePhotoSizeSelectLarge" => "🖼",
        "BsEyeFill" => "👁",
        "BsFolder" => "📁",
        "MdSave" => "💾",
        "BsClipboard" => "📋",
        "BsBoxArrowUpRight" => "⮫",
        "BsGear" | "BsGearFill" => "⚙",
        "BsSliders" | "MdAutoGraph" | "MdShowChart" | "BsGraphDown" => "📈",
        "ImBrightnessContrast" | "ImContrast" | "MdOutlineOpacity" | "BsLayersHalf" | "BsSquareHalf" => "◑",
        "BsPaletteFill" | "MdColorLens" | "MdOutlineColorLens" | "MdColorize" | "MdGradient" | "MdInvertColors" => "🎨",
        "MdFormatColorFill" | "MdOutlineFormatColorFill" | "FaPaintBrush" | "GiRolledCloth" => "🖊",
        "MdCrop" | "MdContentCut" => "✂",
        "MdFlip" => "↔",
        "MdRotate90DegreesCcw" | "MdLoop" | "MdChangeCircle" => "🔄",
        "BsRulers" | "MdExpand" | "BsBoundingBox" | "BsBorderOuter" | "MdBorderAll" | "MdAllOut" => "⛶",
        "BsGrid3X3" | "BsFillGrid3X3GapFill" => "⊞",
        "MdTextFields" => "🗛",
        "MdNumbers" | "MdCalculate" | "CgMathDivide" => "🔢",
        "BsShuffle" | "CgEditNoise" => "🎲",
        "MdBlurOn" | "MdBlurOff" | "MdLens" | "MdFilterAlt" => "💧",
        "MdCallMerge" | "CgMergeVertical" => "⤵",
        "MdCallSplit" => "⤴",
        "MdVideoCameraBack" | "MdVideoLabel" => "🎞",
        "MdOutlineStickyNote2" | "ImInfo" => "📝",
        "MdInput" => "📥",
        "MdAddCircleOutline" => "➕",
        "MdDoubleArrow" => "⏩",
        "MdAutoFixHigh" | "MdOutlineAutoFixHigh" => "✨",
        "MdOutlineAssessment" => "📊",
        "PyTorch" => "🔥",
        "ONNX" => "⚛",
        "NCNN" => "⚡",
        "TensorRT" => "🚀",
        _ => "🔲",
    }
}
