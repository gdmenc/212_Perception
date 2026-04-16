#include <librealsense2/rs.hpp>
#include <opencv2/opencv.hpp>
#include <iostream>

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
    } else if (f.get_profile().format() == RS2_FORMAT_Z16)
        return cv::Mat(cv::Size(w, h), CV_16UC1, (void*)f.get_data(), cv::Mat::AUTO_STEP);
    
    return cv::Mat();
}

int main() {
    try {
        rs2::context ctx;
        std::map<std::string, rs2::colorizer> colorizers;
        std::vector<rs2::pipeline> pipelines;

        auto devices = ctx.query_devices();
        std::cout << "Found " << devices.size() << " RealSense device(s)\n";
        if (devices.size() == 0) {
            std::cerr << "No RealSense devices detected.\n";
            return 1;
        }

        // Collect serial numbers
        std::vector<std::string> serials;
        for (auto&& dev : devices) {
            std::string serial = dev.get_info(RS2_CAMERA_INFO_SERIAL_NUMBER);
            std::cout << "Device: " << dev.get_info(RS2_CAMERA_INFO_NAME)
                      << " [" << serial << "]\n";
            serials.push_back(serial);
        }

        // Start a pipeline per device
        for (auto&& serial : serials) {
            rs2::pipeline pipe(ctx);
            rs2::config cfg;
            cfg.enable_device(serial);
            cfg.enable_stream(RS2_STREAM_COLOR, 640, 480, RS2_FORMAT_BGR8, 30);
            cfg.enable_stream(RS2_STREAM_DEPTH, 640, 480, RS2_FORMAT_Z16, 30);
            pipe.start(cfg);
            pipelines.emplace_back(std::move(pipe));
            colorizers[serial] = rs2::colorizer();
        }

        while (true) {
            for (size_t i = 0; i < pipelines.size(); i++) {
                rs2::frameset fs;
                if (pipelines[i].poll_for_frames(&fs)) {
                    rs2::frame color_frame = fs.get_color_frame();
                    rs2::frame depth_frame = fs.get_depth_frame();

                    if (color_frame) {
                        cv::Mat color_image = frame_to_mat(color_frame);
                        cv::imshow("RGB - " + serials[i], color_image);
                    }
                    if (depth_frame) {
                        cv::Mat depth_colorized = frame_to_mat(
                            colorizers[serials[i]].colorize(depth_frame));
                        cv::imshow("Depth - " + serials[i], depth_colorized);
                    }
                }
            }

            int key = cv::waitKey(1);
            if (key == 27 || key == 'q' || key == 'Q') break;
        }

        for (auto&& pipe : pipelines) pipe.stop();
        cv::destroyAllWindows();
    } catch (const rs2::error& e) {
        std::cerr << "RealSense error: " << e.what() << "\n";
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "Std error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}