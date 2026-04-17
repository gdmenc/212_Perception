// Single-camera color range tuner for Intel RealSense.
//
// Controls (focus any of the OpenCV windows):
//   m : toggle RGB / HSV mode
//   r : reset sliders to full range
//   s : print current low/high values to stdout
//   q or ESC : quit
//
// Slider ranges in RGB mode:  each channel 0-255
// Slider ranges in HSV mode:  H 0-179, S 0-255, V 0-255

#include <librealsense2/rs.hpp>
#include <opencv2/opencv.hpp>
#include <atomic>
#include <csignal>
#include <iostream>
#include <string>

static std::atomic<bool> g_should_quit{false};

static void handle_sigint(int) { g_should_quit.store(true); }

enum class Mode { RGB, HSV };

struct Ranges {
    int c1_low = 0,   c1_high = 255;
    int c2_low = 0,   c2_high = 255;
    int c3_low = 0,   c3_high = 255;
};

static const std::string WIN_ORIGINAL = "Original";
static const std::string WIN_MASK     = "Mask";
static const std::string WIN_RESULT   = "Result";
static const std::string WIN_CONTROLS = "Controls";

static cv::Mat frame_to_mat(const rs2::frame& f) {
    auto vf = f.as<rs2::video_frame>();
    const int w = vf.get_width();
    const int h = vf.get_height();

    if (f.get_profile().format() == RS2_FORMAT_BGR8)
        return cv::Mat(cv::Size(w, h), CV_8UC3, (void*)f.get_data(), cv::Mat::AUTO_STEP);
    if (f.get_profile().format() == RS2_FORMAT_RGB8) {
        cv::Mat rgb(cv::Size(w, h), CV_8UC3, (void*)f.get_data(), cv::Mat::AUTO_STEP);
        cv::Mat bgr;
        cv::cvtColor(rgb, bgr, cv::COLOR_RGB2BGR);
        return bgr;
    }
    return cv::Mat();
}

static void create_trackbars(Ranges& r, Mode mode) {
    cv::destroyWindow(WIN_CONTROLS);
    cv::namedWindow(WIN_CONTROLS, cv::WINDOW_NORMAL);
    cv::resizeWindow(WIN_CONTROLS, 420, 260);

    const int h_max = (mode == Mode::HSV) ? 179 : 255;
    const std::string c1 = (mode == Mode::HSV) ? "H" : "R";
    const std::string c2 = (mode == Mode::HSV) ? "S" : "G";
    const std::string c3 = (mode == Mode::HSV) ? "V" : "B";

    if (r.c1_high > h_max) r.c1_high = h_max;
    if (r.c1_low  > h_max) r.c1_low  = h_max;

    cv::createTrackbar(c1 + " low",  WIN_CONTROLS, &r.c1_low,  h_max);
    cv::createTrackbar(c1 + " high", WIN_CONTROLS, &r.c1_high, h_max);
    cv::createTrackbar(c2 + " low",  WIN_CONTROLS, &r.c2_low,  255);
    cv::createTrackbar(c2 + " high", WIN_CONTROLS, &r.c2_high, 255);
    cv::createTrackbar(c3 + " low",  WIN_CONTROLS, &r.c3_low,  255);
    cv::createTrackbar(c3 + " high", WIN_CONTROLS, &r.c3_high, 255);
}

static void reset_ranges(Ranges& r, Mode mode) {
    r.c1_low = 0;
    r.c1_high = (mode == Mode::HSV) ? 179 : 255;
    r.c2_low = 0; r.c2_high = 255;
    r.c3_low = 0; r.c3_high = 255;
    create_trackbars(r, mode);
}

static void print_ranges(const Ranges& r, Mode mode) {
    if (mode == Mode::HSV) {
        std::cout << "HSV low  = {" << r.c1_low  << ", " << r.c2_low  << ", " << r.c3_low  << "}\n";
        std::cout << "HSV high = {" << r.c1_high << ", " << r.c2_high << ", " << r.c3_high << "}\n";
    } else {
        std::cout << "RGB low  = {" << r.c1_low  << ", " << r.c2_low  << ", " << r.c3_low  << "}  (R, G, B)\n";
        std::cout << "RGB high = {" << r.c1_high << ", " << r.c2_high << ", " << r.c3_high << "}  (R, G, B)\n";
    }
}

int main() try {
    std::signal(SIGINT, handle_sigint);

    rs2::context ctx;
    auto devices = ctx.query_devices();
    if (devices.size() == 0) {
        std::cerr << "No RealSense devices detected.\n";
        return 1;
    }

    std::string serial = devices.front().get_info(RS2_CAMERA_INFO_SERIAL_NUMBER);
    std::string name = "RealSense";
    try {
        name = devices.front().get_info(RS2_CAMERA_INFO_NAME);
    } catch (const rs2::error& e) {
        std::cerr << "Warning: could not query camera name (" << e.what()
                  << "). If this persists, unplug and replug the camera.\n";
    }
    std::cout << "Using camera: " << name << " [" << serial << "]\n";

    rs2::pipeline pipe(ctx);
    rs2::config cfg;
    cfg.enable_device(serial);
    cfg.enable_stream(RS2_STREAM_COLOR, 640, 480, RS2_FORMAT_BGR8, 30);
    pipe.start(cfg);

    Mode mode = Mode::HSV;
    Ranges ranges;
    reset_ranges(ranges, mode);

    cv::namedWindow(WIN_ORIGINAL, cv::WINDOW_AUTOSIZE);
    cv::namedWindow(WIN_MASK,     cv::WINDOW_AUTOSIZE);
    cv::namedWindow(WIN_RESULT,   cv::WINDOW_AUTOSIZE);

    std::cout << "Keys: m=toggle RGB/HSV, r=reset, s=print values, q/ESC=quit\n";
    std::cout << "Mode: " << (mode == Mode::HSV ? "HSV" : "RGB") << "\n";

    bool has_received_frame = false;
    bool warned_no_color     = false;

    while (!g_should_quit.load()) {
        rs2::frameset fs;
        if (!pipe.poll_for_frames(&fs)) {
            if (!has_received_frame) {
                std::cout << "Waiting for frames from camera [" << serial << "]\n";
            }
            int k = cv::waitKey(1);
            if (k == 27 || k == 'q' || k == 'Q') break;
            continue;
        }

        rs2::frame color_frame = fs.get_color_frame();
        if (!color_frame) {
            if (!warned_no_color) {
                std::cout << "Camera [" << serial
                          << "] returned a frameset without a color frame\n";
                warned_no_color = true;
            }
            continue;
        }

        if (!has_received_frame) {
            has_received_frame = true;
            std::cout << "Receiving color frames from camera [" << serial << "]\n";
        }

        cv::Mat bgr = frame_to_mat(color_frame).clone();

        cv::Mat src;
        if (mode == Mode::HSV)      cv::cvtColor(bgr, src, cv::COLOR_BGR2HSV);
        else /* Mode::RGB */        cv::cvtColor(bgr, src, cv::COLOR_BGR2RGB);

        cv::Scalar low (ranges.c1_low,  ranges.c2_low,  ranges.c3_low);
        cv::Scalar high(ranges.c1_high, ranges.c2_high, ranges.c3_high);

        cv::Mat mask, result;
        cv::inRange(src, low, high, mask);
        cv::bitwise_and(bgr, bgr, result, mask);

        std::string label = (mode == Mode::HSV) ? "HSV mode" : "RGB mode";
        cv::putText(bgr, label, {10, 25},
                    cv::FONT_HERSHEY_SIMPLEX, 0.7, {0, 255, 0}, 2);

        cv::imshow(WIN_ORIGINAL, bgr);
        cv::imshow(WIN_MASK,     mask);
        cv::imshow(WIN_RESULT,   result);

        int key = cv::waitKey(1);
        if (key == 'q' || key == 'Q' || key == 27) break;
        if (key == 'm' || key == 'M') {
            mode = (mode == Mode::HSV) ? Mode::RGB : Mode::HSV;
            reset_ranges(ranges, mode);
            std::cout << "Mode: " << (mode == Mode::HSV ? "HSV" : "RGB") << "\n";
        }
        if (key == 'r' || key == 'R') reset_ranges(ranges, mode);
        if (key == 's' || key == 'S') print_ranges(ranges, mode);
    }

    pipe.stop();
    cv::destroyAllWindows();
    return 0;
} catch (const rs2::error& e) {
    std::cerr << "RealSense error: " << e.what() << "\n";
    return 1;
} catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
}
