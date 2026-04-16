#include <librealsense2/rs.hpp>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>

// ─────────────────────────────────────────────
//  HSV color ranges (H: 0-180, S: 0-255, V: 0-255)
//  Tune these for your lighting conditions.
// ─────────────────────────────────────────────

// Pink tape (bright magenta-pink)
const cv::Scalar PINK_LOW  = {145, 40,  120};
const cv::Scalar PINK_HIGH = {175, 220, 255};

// // Red (wraps around 0 in OpenCV hue)
// const cv::Scalar RED_LOW1  = {  0, 120,  80};
// const cv::Scalar RED_HIGH1 = { 10, 255, 255};
// const cv::Scalar RED_LOW2  = {168, 120,  80};
// const cv::Scalar RED_HIGH2 = {180, 255, 255};

// Orange (plates)
const cv::Scalar ORANGE_LOW  = { 10, 120, 100};
const cv::Scalar ORANGE_HIGH = { 25, 255, 255};

// Purple (plates)
const cv::Scalar PURPLE_LOW  = {120,  50,  50};
const cv::Scalar PURPLE_HIGH = {145, 255, 255};

// Blue tray
const cv::Scalar BLUE_LOW  = {100, 100,  50};
const cv::Scalar BLUE_HIGH = {130, 255, 255};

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
const double MIN_AREA = 500.0;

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

// Build a binary mask from one or two HSV ranges, then clean it up.
cv::Mat build_mask(const cv::Mat& hsv,
                   const cv::Scalar& low1,  const cv::Scalar& high1,
                   const cv::Scalar* low2 = nullptr,
                   const cv::Scalar* high2 = nullptr) {
    cv::Mat mask;
    cv::inRange(hsv, low1, high1, mask);
    if (low2 && high2) {
        cv::Mat mask2;
        cv::inRange(hsv, *low2, *high2, mask2);
        mask |= mask2;
    }
    // Morphological open (removes small noise) then dilate (fills small holes)
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, {5, 5});
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN,  kernel);
    cv::morphologyEx(mask, mask, cv::MORPH_DILATE, kernel);
    return mask;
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
void draw_box(cv::Mat& img, const cv::Rect& r,
              const cv::Scalar& color, const std::string& label,
              int thickness = 2) {
    cv::rectangle(img, r, color, thickness);
    if (!label.empty())
        cv::putText(img, label,
                    {r.x, r.y - 6},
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

// ─────────────────────────────────────────────
//  Per-frame processing
// ─────────────────────────────────────────────
void process_frame(cv::Mat& img) {
    cv::Mat hsv;
    cv::cvtColor(img, hsv, cv::COLOR_BGR2HSV);

    // ── Build masks ──────────────────────────
    cv::Mat pink_mask   = build_mask(hsv, PINK_LOW,   PINK_HIGH);
    // cv::Mat red_mask    = build_mask(hsv, RED_LOW1,   RED_HIGH1, &RED_LOW2, &RED_HIGH2);
    cv::Mat orange_mask = build_mask(hsv, ORANGE_LOW, ORANGE_HIGH);
    cv::Mat purple_mask = build_mask(hsv, PURPLE_LOW, PURPLE_HIGH);
    cv::Mat blue_mask   = build_mask(hsv, BLUE_LOW,   BLUE_HIGH);

    // ── Find blobs ───────────────────────────
    std::vector<cv::Rect> pink_rects   = find_blobs(pink_mask);
    // std::vector<cv::Rect> red_rects    = find_blobs(red_mask);
    std::vector<cv::Rect> orange_rects = find_blobs(orange_mask);
    std::vector<cv::Rect> purple_rects = find_blobs(purple_mask);
    std::vector<cv::Rect> blue_rects   = find_blobs(blue_mask);

    // ── Draw pink station boxes ──────────────
    int tr_idx = top_right_index(pink_rects);
    for (int i = 0; i < (int)pink_rects.size(); ++i) {
        bool is_target = (i == tr_idx);
        draw_box(img, pink_rects[i], COLOR_PINK,
                 is_target ? "STATION (target)" : "STATION",
                 is_target ? 3 : 2);
    }

    // ── Draw red blobs ───────────────────────
    // for (const auto& r : red_rects)
    //     draw_box(img, r, COLOR_RED, "red");

    // ── Draw orange plates ───────────────────
    for (const auto& r : orange_rects)
        draw_box(img, r, COLOR_ORANGE, "plate");

    // ── Draw purple plates ───────────────────
    for (const auto& r : purple_rects)
        draw_box(img, r, COLOR_PURPLE, "plate");

    // ── Draw blue tray ───────────────────────
    // Use the largest blue blob as the tray.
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
    if (tray_found && tr_idx >= 0)
        tray_in_station = rect_inside(tray_rect, pink_rects[tr_idx]);

    // ── Status overlay ───────────────────────
    std::string status;
    cv::Scalar status_color;
    if (!tray_found) {
        status = "TRAY NOT DETECTED";
        status_color = COLOR_WHITE;
    } else if (tr_idx < 0) {
        status = "STATION NOT DETECTED";
        status_color = COLOR_WHITE;
    } else if (tray_in_station) {
        status = "TRAY IN STATION  [OK]";
        status_color = COLOR_GREEN;
    } else {
        status = "TRAY NOT IN STATION";
        status_color = COLOR_RED;
    }

    // Draw status bar at the bottom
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

        std::cout << "Press 'q' or ESC to quit.\n";
        std::cout << "Press 'd' to toggle HSV debug masks.\n";

        bool show_debug = false;

        while (true) {
            for (size_t i = 0; i < pipelines.size(); ++i) {
                rs2::frameset fs;
                if (!pipelines[i].poll_for_frames(&fs)) continue;

                rs2::frame color_frame = fs.get_color_frame();
                if (!color_frame) continue;

                cv::Mat img = frame_to_mat(color_frame).clone();

                if (show_debug) {
                    // Show individual HSV masks for tuning
                    cv::Mat hsv;
                    cv::cvtColor(img, hsv, cv::COLOR_BGR2HSV);

                    auto show_mask = [&](const cv::Mat& mask, const std::string& name){
                        cv::Mat vis;
                        cv::cvtColor(mask, vis, cv::COLOR_GRAY2BGR);
                        cv::imshow(name + " - " + serials[i], vis);
                    };

                    show_mask(build_mask(hsv, PINK_LOW, PINK_HIGH),           "pink");
                    // show_mask(build_mask(hsv, RED_LOW1, RED_HIGH1,
                    //                     &RED_LOW2, &RED_HIGH2),               "red");
                    show_mask(build_mask(hsv, ORANGE_LOW, ORANGE_HIGH),       "orange");
                    show_mask(build_mask(hsv, PURPLE_LOW, PURPLE_HIGH),       "purple");
                    show_mask(build_mask(hsv, BLUE_LOW, BLUE_HIGH),           "blue");
                }

                process_frame(img);
                cv::imshow("Color Detection - " + serials[i], img);
            }

            int key = cv::waitKey(1);
            if (key == 27 || key == 'q' || key == 'Q') break;
            if (key == 'd' || key == 'D') {
                show_debug = !show_debug;
                if (!show_debug) cv::destroyAllWindows();
                std::cout << "Debug masks: " << (show_debug ? "ON" : "OFF") << "\n";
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
