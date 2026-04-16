#include <librealsense2/rs.hpp> 
#include <map>
#include <vector>

#include <librealsense2/rs.hpp>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>
#include <string>
#include <vector>

class RealSenseHandler {
private:
    rs2::pipeline pipe;
    rs2::config cfg;
    rs2::colorizer color_map;
    
public:
    RealSenseHandler() {
        // Configure streams
        cfg.enable_stream(RS2_STREAM_COLOR, 640, 480, RS2_FORMAT_BGR8, 30);
        cfg.enable_stream(RS2_STREAM_DEPTH, 640, 480, RS2_FORMAT_Z16, 30);
    }
    
    // Stream and visualize RGB and Depth images
    void streamAndVisualize() {
        pipe.start(cfg);
        
        std::cout << "Streaming started. Press 's' to save images, 'p' to save point cloud, 'q' to quit." << std::endl;
        
        while (true) {
            rs2::frameset frames = pipe.wait_for_frames();
            
            // Get RGB frame
            rs2::frame color_frame = frames.get_color_frame();
            rs2::frame depth_frame = frames.get_depth_frame();
            
            // Convert to OpenCV Mat
            cv::Mat color_image = frame_to_mat(color_frame);
            cv::Mat depth_colorized = frame_to_mat(color_map.colorize(depth_frame));
            
            // Display images
            cv::imshow("RGB Image", color_image);
            cv::imshow("Depth Image", depth_colorized);
            
            char key = cv::waitKey(1);
            if (key == 'q' || key == 'Q') {
                break;
            } else if (key == 's' || key == 'S') {
                saveImages(color_frame, depth_frame);
            } else if (key == 'p' || key == 'P') {
                savePointCloud(frames);
            }
        }
        
        pipe.stop();
        cv::destroyAllWindows();
    }
    
    // Save RGB and Depth images to disk
    void saveImages(const rs2::frame& color_frame, const rs2::frame& depth_frame) {
        static int image_count = 0;
        
        // Convert frames to OpenCV Mat
        cv::Mat color_image = frame_to_mat(color_frame);
        cv::Mat depth_image = frame_to_mat(depth_frame);
        
        // Generate filenames with timestamp
        std::string color_filename = "rgb_image_" + std::to_string(image_count) + ".png";
        std::string depth_filename = "depth_image_" + std::to_string(image_count) + ".png";
        
        // Save images
        cv::imwrite(color_filename, color_image);
        cv::imwrite(depth_filename, depth_image);
        
        std::cout << "Saved: " << color_filename << " and " << depth_filename << std::endl;
        image_count++;
    }
    
    // Save colored point cloud to disk (PLY format)
    void savePointCloud(const rs2::frameset& frames) {
        static int pc_count = 0;
        
        rs2::pointcloud pc;
        rs2::points points;
        
        auto color_frame = frames.get_color_frame();
        auto depth_frame = frames.get_depth_frame();
        
        // Map color to point cloud
        pc.map_to(color_frame);
        points = pc.calculate(depth_frame);
        
        std::string filename = "pointcloud_" + std::to_string(pc_count) + ".ply";
        
        // Export to PLY
        points.export_to_ply(filename, color_frame);
        
        std::cout << "Saved point cloud: " << filename << std::endl;
        pc_count++;
    }
    
    // Visualize colored point cloud from disk using PCL-style visualization
    void visualizePointCloudFromFile(const std::string& filename) {
        std::cout << "Loading point cloud from: " << filename << std::endl;
        
        // Read PLY file
        std::ifstream file(filename);
        if (!file.is_open()) {
            std::cerr << "Error: Could not open file " << filename << std::endl;
            return;
        }
        
        struct Vertex {
            float x, y, z;
            uint8_t r, g, b;
        };
        
        std::vector<Vertex> vertices;
        std::string line;
        int vertex_count = 0;
        bool in_header = true;
        
        // Parse PLY header
        while (std::getline(file, line)) {
            if (line.find("element vertex") != std::string::npos) {
                sscanf(line.c_str(), "element vertex %d", &vertex_count);
            }
            if (line == "end_header") {
                in_header = false;
                break;
            }
        }
        
        // Read vertex data
        vertices.reserve(vertex_count);
        for (int i = 0; i < vertex_count; i++) {
            Vertex v;
            int r, g, b;
            if (file >> v.x >> v.y >> v.z >> r >> g >> b) {
                v.r = static_cast<uint8_t>(r);
                v.g = static_cast<uint8_t>(g);
                v.b = static_cast<uint8_t>(b);
                
                // Filter invalid points
                if (!std::isnan(v.x) && !std::isnan(v.y) && !std::isnan(v.z)) {
                    vertices.push_back(v);
                }
            }
        }
        
        file.close();
        
        std::cout << "Loaded " << vertices.size() << " points" << std::endl;
        
        // Create visualization window with 3D projection
        const int width = 800, height = 600;
        cv::Mat display(height, width, CV_8UC3, cv::Scalar(0, 0, 0));
        
        // Simple orthographic projection
        float scale = 500.0f;
        float offset_x = width / 2.0f;
        float offset_y = height / 2.0f;
        
        std::cout << "Visualizing point cloud. Press any key to close." << std::endl;
        
        for (const auto& v : vertices) {
            // Project 3D point to 2D (simple orthographic)
            int x = static_cast<int>(v.x * scale + offset_x);
            int y = static_cast<int>(-v.y * scale + offset_y);
            
            if (x >= 0 && x < width && y >= 0 && y < height) {
                cv::circle(display, cv::Point(x, y), 1, 
                          cv::Scalar(v.b, v.g, v.r), -1);
            }
        }
        
        cv::imshow("Point Cloud Visualization", display);
        cv::waitKey(0);
        cv::destroyAllWindows();
    }
    
private:
    // Helper function to convert RealSense frame to OpenCV Mat
    cv::Mat frame_to_mat(const rs2::frame& f) {
        auto vf = f.as<rs2::video_frame>();
        const int w = vf.get_width();
        const int h = vf.get_height();
        
        if (f.get_profile().format() == RS2_FORMAT_BGR8) {
            return cv::Mat(cv::Size(w, h), CV_8UC3, (void*)f.get_data(), cv::Mat::AUTO_STEP);
        } else if (f.get_profile().format() == RS2_FORMAT_RGB8) {
            cv::Mat rgb(cv::Size(w, h), CV_8UC3, (void*)f.get_data(), cv::Mat::AUTO_STEP);
            cv::Mat bgr;
            cv::cvtColor(rgb, bgr, cv::COLOR_RGB2BGR);
            return bgr;
        } else if (f.get_profile().format() == RS2_FORMAT_Z16) {
            return cv::Mat(cv::Size(w, h), CV_16UC1, (void*)f.get_data(), cv::Mat::AUTO_STEP);
        }
        
        return cv::Mat();
    }
};

int main(int argc, char** argv) {
    try {
        RealSenseHandler rs_handler;
        
        if (argc > 1) {
            // Visualize point cloud from file
            std::string filename = argv[1];
            rs_handler.visualizePointCloudFromFile(filename);
        } else {
            // Start streaming and visualization
            rs_handler.streamAndVisualize();
        }
        
    } catch (const rs2::error& e) {
        std::cerr << "RealSense error: " << e.what() << std::endl;
        return EXIT_FAILURE;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return EXIT_FAILURE;
    }
    
    return EXIT_SUCCESS;
}

