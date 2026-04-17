// color_detection.cpp — multi-camera RealSense color detector.
// Thresholds pink stations, orange/purple plates, and a blue tray per frame.
// Calibration: press 'n' to lock the top-right pink rect (median-smoothed);
// locked mode then checks if the tray sits inside it (with px tolerance).
// Keys: n lock, d toggle mask debug, q/ESC quit. Tuning constants at top.

#include <librealsense2/rs.hpp>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <deque>
#include <string>
#include <algorithm>
#include <cmath>

// ─────────────────────────────────────────────
//  Color ranges
//  HSV values are (H: 0-180, S: 0-255, V: 0-255)
//  RGB values are (R: 0-255, G: 0-255, B: 0-255)
//  Set `space` per color to pick which space the range is in.
// ─────────────────────────────────────────────

enum class ColorSpace { HSV, RGB };

struct ColorRange {
    ColorSpace  space;
    cv::Scalar  low;
    cv::Scalar  high;
};

// Pink tape (bright magenta-pink)
const ColorRange PINK   = { ColorSpace::RGB, {202,  40,   0}, {255, 145, 255} };
// alt HSV: { ColorSpace::HSV, {145,  40, 120}, {175, 220, 255} };

// Orange (plates)
const ColorRange ORANGE = { ColorSpace::HSV, { 10, 120, 100}, { 25, 255, 255} };
// alt RGB: { ColorSpace::RGB, {200,  80,   0}, {255, 190,  80} };  // placeholder, retune

// Purple (plates)
const ColorRange PURPLE = { ColorSpace::HSV, {126,  59, 4}, {169, 152, 187} };
// alt RGB: { ColorSpace::RGB, {126,  50, 103}, {200, 138, 230} };

// Blue tray
const ColorRange BLUE   = { ColorSpace::RGB, {  0, 122, 110}, {115, 255, 255} };
// alt HSV: { ColorSpace::HSV, {100, 100,  50}, {130, 255, 255} };

// // Red (wraps around 0 in OpenCV hue) – keep for reference if re-enabled
// const cv::Scalar RED_LOW1  = {  0, 120,  80};
// const cv::Scalar RED_HIGH1 = { 10, 255, 255};
// const cv::Scalar RED_LOW2  = {168, 120,  80};
// const cv::Scalar RED_HIGH2 = {180, 255, 255};

// ─────────────────────────────────────────────
//  Draw colors (BGR)
// ─────────────────────────────────────────────
const cv::Scalar COLOR_PINK   = {203, 192, 255};
// const cv::Scalar COLOR_RED    = {  0,   0, 255};
const cv::Scalar COLOR_ORANGE = {  0, 165, 255};
const cv::Scalar COLOR_PURPLE = {128,   0, 128};
const cv::Scalar COLOR_BLUE   = {255,   0,   0};
const cv::Scalar COLOR_WHITE  = {255, 255, 255};
const cv::Scalar COLOR_GREEN  = {  0, 255,   0};
const cv::Scalar COLOR_RED    = {  0,   0, 255};

// Minimum contour area to filter noise (pixels²)
const double MIN_AREA = 1000.0;

// Tolerance (in pixels) applied to the locked station rect when checking
// whether the tray is inside it. Larger = more forgiving.
const int STATION_TOLERANCE_PX = 25;

// Temporal smoothing window (in frames) used when locking the target station.
// When 'n' is pressed, the locked rect is the componentwise median of the last
// N valid top-right detections. The buffer is cleared on a missed detection so
// we only smooth over consecutive frames where the station was actually seen.
const size_t SMOOTH_WINDOW_N = 15;

// Per-camera calibration state.
struct Calibration {
    bool locked = false;
    cv::Rect station;  // in image (BGR) pixel coords
};

// ─────────────────────────────────────────────
//  Helpers
// ─────────────────────────────────────────────

cv::Mat frame_to_mat(const rs2::frame& f) {
    auto vf = f.as<rs2::video_frame>();
    const int w = vf.get_width();
    const int h = vf.get_height();

    if (f.get_profile().format() == RS2_FORMAT_BGR8)
        return cv::Mat(cv::Size(w, h), CV_8UC3, (void*)f.get_data(), cv::Mat::AUTO_STEP);
    else if (f.get_profile().format() == RS2_FORMAT_RGB8) {
        cv::Mat rgb(cv::Size(w, h), CV_8UC3, (void*)f.get_data(), cv::Mat::AUTO_STEP);
        cv::Mat bgr;
        cv::cvtColor(rgb, bgr, cv::COLOR_RGB2BGR);
        return bgr;
    }
    return cv::Mat();
}

// Build a binary mask from one or two ranges, then clean it up.
// `src` should already be in the color space matching `low1` / `high1`.
cv::Mat build_mask(const cv::Mat& src,
                   const cv::Scalar& low1,  const cv::Scalar& high1,
                   const cv::Scalar* low2 = nullptr,
                   const cv::Scalar* high2 = nullptr) {
    cv::Mat mask;
    cv::inRange(src, low1, high1, mask);
    if (low2 && high2) {
        cv::Mat mask2;
        cv::inRange(src, *low2, *high2, mask2);
        mask |= mask2;
    }
    // Morphological open (removes small noise) then dilate (fills small holes)
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, {5, 5});
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN,  kernel);
    // cv::morphologyEx(mask, mask, cv::MORPH_DILATE, kernel);
    return mask;
}

// Build a mask for a ColorRange by picking the matching source image.
cv::Mat build_mask_for(const ColorRange& cr,
                       const cv::Mat& hsv, const cv::Mat& rgb) {
    const cv::Mat& src = (cr.space == ColorSpace::HSV) ? hsv : rgb;
    return build_mask(src, cr.low, cr.high);
}

// Return bounding rects for all blobs above MIN_AREA.
std::vector<cv::Rect> find_blobs(const cv::Mat& mask) {
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    std::vector<cv::Rect> rects;
    for (const auto& c : contours) {
        if (cv::contourArea(c) >= MIN_AREA)
            rects.push_back(cv::boundingRect(c));
    }
    return rects;
}

// Circularity: 1.0 = perfect circle, <0.7 = more rectangular.
double circularity(const std::vector<cv::Point>& contour) {
    double area = cv::contourArea(contour);
    double perim = cv::arcLength(contour, true);
    if (perim < 1e-6) return 0.0;
    return 4.0 * M_PI * area / (perim * perim);
}

// Draw a box (and optional label) on the image.
// If label_below is true, the label is drawn just under the box instead of above.
void draw_box(cv::Mat& img, const cv::Rect& r,
              const cv::Scalar& color, const std::string& label,
              int thickness = 2,
              bool label_below = false) {
    cv::rectangle(img, r, color, thickness);
    if (label.empty()) return;

    cv::Point org = label_below
        ? cv::Point{r.x, std::min(img.rows - 6, r.y + r.height + 20)}
        : cv::Point{r.x, r.y - 6};
    cv::putText(img, label, org,
                cv::FONT_HERSHEY_SIMPLEX, 0.55, color, 2);
}

// "Top-right-most" = maximise (right_edge - top_edge).
// Returns index into rects, or -1 if empty.
int top_right_index(const std::vector<cv::Rect>& rects) {
    if (rects.empty()) return -1;
    int best = 0;
    int best_score = (rects[0].x + rects[0].width) - rects[0].y;
    for (int i = 1; i < (int)rects.size(); ++i) {
        int score = (rects[i].x + rects[i].width) - rects[i].y;
        if (score > best_score) { best_score = score; best = i; }
    }
    return best;
}

// True if rect `inner` is fully contained in rect `outer`.
bool rect_inside(const cv::Rect& inner, const cv::Rect& outer) {
    return (inner.x          >= outer.x &&
            inner.y          >= outer.y &&
            inner.x + inner.width  <= outer.x + outer.width &&
            inner.y + inner.height <= outer.y + outer.height);
}

// Inflate a rect by `px` on every side, clipped to image bounds.
cv::Rect inflate_rect(const cv::Rect& r, int px, const cv::Size& bounds) {
    cv::Rect out(r.x - px, r.y - px, r.width + 2 * px, r.height + 2 * px);
    return out & cv::Rect(0, 0, bounds.width, bounds.height);
}

// Componentwise median of a buffer of rects. Used to smooth the locked
// station rect over a short history window.
cv::Rect median_rect(const std::deque<cv::Rect>& buf) {
    const size_t n = buf.size();
    std::vector<int> xs, ys, ws, hs;
    xs.reserve(n); ys.reserve(n); ws.reserve(n); hs.reserve(n);
    for (const auto& r : buf) {
        xs.push_back(r.x);
        ys.push_back(r.y);
        ws.push_back(r.width);
        hs.push_back(r.height);
    }
    auto med = [](std::vector<int>& v) {
        std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
        return v[v.size() / 2];
    };
    return { med(xs), med(ys), med(ws), med(hs) };
}

// ─────────────────────────────────────────────
//  Per-frame processing
//
//  Returns the current top-right pink station in `out_tr` / `out_has_tr`
//  so calibration in main() can snapshot it when the user presses 'n'.
//
//  If `calib.locked` is true, pink station detection is skipped entirely and
//  the locked rect is drawn and used for tray-in-station with tolerance.
// ─────────────────────────────────────────────
void process_frame(cv::Mat& img,
                   const Calibration& calib,
                   bool& out_has_tr, cv::Rect& out_tr) {
    out_has_tr = false;
    out_tr = {};

    cv::Mat hsv, rgb;
    cv::cvtColor(img, hsv, cv::COLOR_BGR2HSV);
    cv::cvtColor(img, rgb, cv::COLOR_BGR2RGB);

    // Always detect these:
    cv::Mat orange_mask = build_mask_for(ORANGE, hsv, rgb);
    cv::Mat purple_mask = build_mask_for(PURPLE, hsv, rgb);
    cv::Mat blue_mask   = build_mask_for(BLUE,   hsv, rgb);

    std::vector<cv::Rect> orange_rects = find_blobs(orange_mask);
    std::vector<cv::Rect> purple_rects = find_blobs(purple_mask);
    std::vector<cv::Rect> blue_rects   = find_blobs(blue_mask);

    // ── Station handling ─────────────────────
    // In calibration mode: run pink detection, draw all stations,
    // highlight the top-right and label it below the box.
    // In locked mode: skip pink detection, draw the locked rect only.
    cv::Rect station_rect;
    bool     station_known = false;

    if (!calib.locked) {
        cv::Mat pink_mask = build_mask_for(PINK, hsv, rgb);
        std::vector<cv::Rect> pink_rects = find_blobs(pink_mask);
        int tr_idx = top_right_index(pink_rects);

        for (int i = 0; i < (int)pink_rects.size(); ++i) {
            bool is_target = (i == tr_idx);
            draw_box(img, pink_rects[i], COLOR_PINK,
                     is_target ? "STATION (target) - press N to lock" : "STATION",
                     is_target ? 3 : 2,
                     /*label_below=*/is_target);
        }

        if (tr_idx >= 0) {
            out_has_tr = true;
            out_tr = pink_rects[tr_idx];
            station_rect = pink_rects[tr_idx];
            station_known = true;
        }
    } else {
        station_rect = calib.station;
        station_known = true;
        draw_box(img, station_rect, COLOR_PINK, "STATION (target)",
                 3, /*label_below=*/true);
    }

    // ── Draw orange / purple plates ──────────
    for (const auto& r : orange_rects) draw_box(img, r, COLOR_ORANGE, "plate");
    for (const auto& r : purple_rects) draw_box(img, r, COLOR_PURPLE, "plate");

    // ── Draw blue tray (largest blue blob) ───
    cv::Rect tray_rect;
    bool tray_found = false;
    if (!blue_rects.empty()) {
        tray_rect = *std::max_element(blue_rects.begin(), blue_rects.end(),
            [](const cv::Rect& a, const cv::Rect& b){
                return a.area() < b.area();
            });
        tray_found = true;
        draw_box(img, tray_rect, COLOR_BLUE, "TRAY", 3);
    }

    // ── Containment check ────────────────────
    bool tray_in_station = false;
    if (tray_found && station_known) {
        cv::Rect accept = calib.locked
            ? inflate_rect(station_rect, STATION_TOLERANCE_PX, img.size())
            : station_rect;
        tray_in_station = rect_inside(tray_rect, accept);
    }

    // ── Status overlay ───────────────────────
    std::string status;
    cv::Scalar  status_color;
    if (!calib.locked) {
        status = out_has_tr
            ? "CALIBRATION: press N to lock target station"
            : "CALIBRATION: waiting for top-right station";
        status_color = COLOR_WHITE;
    } else if (!tray_found) {
        status = "TRAY NOT DETECTED";
        status_color = COLOR_WHITE;
    } else if (tray_in_station) {
        status = "TRAY IN STATION  [OK]";
        status_color = COLOR_GREEN;
    } else {
        status = "TRAY NOT IN STATION";
        status_color = COLOR_RED;
    }

    int bar_y = img.rows - 40;
    cv::rectangle(img, {0, bar_y, img.cols, 40}, {30, 30, 30}, cv::FILLED);
    cv::putText(img, status,
                {10, img.rows - 12},
                cv::FONT_HERSHEY_SIMPLEX, 0.75, status_color, 2);
}

// ─────────────────────────────────────────────
//  Main – RealSense loop
// ─────────────────────────────────────────────
int main() {
    try {
        rs2::context ctx;
        std::vector<rs2::pipeline> pipelines;
        std::vector<std::string> serials;

        auto devices = ctx.query_devices();
        std::cout << "Found " << devices.size() << " RealSense device(s)\n";
        if (devices.size() == 0) {
            std::cerr << "No RealSense devices detected.\n";
            return 1;
        }

        for (auto&& dev : devices) {
            std::string serial = dev.get_info(RS2_CAMERA_INFO_SERIAL_NUMBER);
            std::cout << "Device: " << dev.get_info(RS2_CAMERA_INFO_NAME)
                      << " [" << serial << "]\n";
            serials.push_back(serial);
        }

        for (auto&& serial : serials) {
            rs2::pipeline pipe(ctx);
            rs2::config cfg;
            cfg.enable_device(serial);
            cfg.enable_stream(RS2_STREAM_COLOR, 640, 480, RS2_FORMAT_BGR8, 30);
            pipe.start(cfg);
            pipelines.emplace_back(std::move(pipe));
        }

        std::cout << "Press 'n' to lock target station per camera.\n";
        std::cout << "Press 'q' or ESC to quit.\n";
        std::cout << "Press 'd' to toggle HSV debug masks.\n";

        bool show_debug = false;
        std::vector<bool>       has_received_frame(pipelines.size(), false);
        std::vector<Calibration> calibs(pipelines.size());
        // Rolling history of the top-right station per camera, used to median-
        // smooth the rect we lock when the user presses 'n'. Cleared on miss.
        std::vector<std::deque<cv::Rect>> tr_history(pipelines.size());

        while (true) {
            for (size_t i = 0; i < pipelines.size(); ++i) {
                rs2::frameset fs;
                if (!pipelines[i].poll_for_frames(&fs)) {
                    if (!has_received_frame[i]) {
                        std::cout << "Waiting for frames from camera [" << serials[i] << "]\n";
                    }
                    continue;
                }

                rs2::frame color_frame = fs.get_color_frame();
                if (!color_frame) {
                    if (!has_received_frame[i]) {
                        std::cout << "Camera [" << serials[i] << "] returned a frameset without a color frame\n";
                    }
                    continue;
                }

                if (!has_received_frame[i]) {
                    has_received_frame[i] = true;
                    std::cout << "Receiving color frames from camera [" << serials[i] << "]\n";
                }

                cv::Mat img = frame_to_mat(color_frame).clone();

                if (show_debug) {
                    cv::Mat hsv, rgb;
                    cv::cvtColor(img, hsv, cv::COLOR_BGR2HSV);
                    cv::cvtColor(img, rgb, cv::COLOR_BGR2RGB);

                    auto show_mask = [&](const cv::Mat& mask, const std::string& name){
                        cv::Mat vis;
                        cv::cvtColor(mask, vis, cv::COLOR_GRAY2BGR);
                        cv::imshow(name + " - " + serials[i], vis);
                    };

                    show_mask(build_mask_for(PINK,   hsv, rgb), "pink");
                    show_mask(build_mask_for(ORANGE, hsv, rgb), "orange");
                    show_mask(build_mask_for(PURPLE, hsv, rgb), "purple");
                    show_mask(build_mask_for(BLUE,   hsv, rgb), "blue");
                }

                bool has_tr = false;
                cv::Rect tr;
                process_frame(img, calibs[i], has_tr, tr);

                if (!calibs[i].locked) {
                    if (has_tr) {
                        tr_history[i].push_back(tr);
                        if (tr_history[i].size() > SMOOTH_WINDOW_N) {
                            tr_history[i].pop_front();
                        }
                    } else {
                        tr_history[i].clear();
                    }
                }

                cv::imshow("Color Detection - " + serials[i], img);
            }

            int key = cv::waitKey(1);
            if (key == 27 || key == 'q' || key == 'Q') break;
            if (key == 'd' || key == 'D') {
                show_debug = !show_debug;
                if (!show_debug) cv::destroyAllWindows();
                std::cout << "Debug masks: " << (show_debug ? "ON" : "OFF") << "\n";
            }
            if (key == 'n' || key == 'N') {
                for (size_t i = 0; i < pipelines.size(); ++i) {
                    if (calibs[i].locked) continue;
                    if (tr_history[i].empty()) {
                        std::cout << "Camera [" << serials[i]
                                  << "] has no target station detections yet; hold 'n' once the station is visible.\n";
                        continue;
                    }

                    cv::Rect smoothed  = median_rect(tr_history[i]);
                    calibs[i].locked   = true;
                    calibs[i].station  = smoothed;
                    std::cout << "Locked station for camera [" << serials[i]
                              << "] at {" << smoothed.x << ", " << smoothed.y << ", "
                              << smoothed.width << "x" << smoothed.height
                              << "} (median of " << tr_history[i].size()
                              << " frame" << (tr_history[i].size() == 1 ? "" : "s") << ")\n";
                    tr_history[i].clear();
                }
            }
        }

        for (auto&& pipe : pipelines) pipe.stop();
        cv::destroyAllWindows();

    } catch (const rs2::error& e) {
        std::cerr << "RealSense error: " << e.what() << "\n";
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
