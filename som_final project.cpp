#include <iostream>
#include <vector>
#include <cmath>
#include <fstream>
#include <sstream>
#include <random>
#include <algorithm>

using namespace std;

int main(int argc, char** argv) {
    if (argc < 2) {
        cout << "Usage: ./som_model <dataset.csv>\n";
        return 1;
    }
    string filename = argv[1];
    
    // 1. Load the Wine Quality dataset
    ifstream file(filename);
    string line;
    getline(file, line); // Skip the header line
    
    vector<vector<double>> data;
    while (getline(file, line)) {
        stringstream ss(line);
        string val;
        vector<double> row;
        // The wine dataset uses ';' as a delimiter
        while (getline(ss, val, ';')) {
            row.push_back(stod(val));
        }
        // Discard the last column ('quality') for unsupervised learning
        if (!row.empty()) {
            row.pop_back();
            data.push_back(row);
        }
    }
    
    int num_samples = data.size();
    int num_features = data[0].size();
    cout << "Data loaded: " << num_samples << " samples, " << num_features << " features.\n";
    
    // 2. Min-Max Normalization
    vector<double> mins(num_features, 1e9), maxs(num_features, -1e9);
    for (int i = 0; i < num_samples; ++i) {
        for (int j = 0; j < num_features; ++j) {
            mins[j] = min(mins[j], data[i][j]);
            maxs[j] = max(maxs[j], data[i][j]);
        }
    }
    for (int i = 0; i < num_samples; ++i) {
        for (int j = 0; j < num_features; ++j) {
            if (maxs[j] - mins[j] > 0)
                data[i][j] = (data[i][j] - mins[j]) / (maxs[j] - mins[j]);
        }
    }
    
    // 3. SOM Parameters
    int M = 20;             // 20x20 grid
    int T = 1000;           // Total epochs
    double alpha0 = 0.5;    // Initial learning rate
    double sigma0 = 10.0;   // Initial neighborhood radius
    
    // Random initialization of the grid weights
    mt19937 gen(42);
    uniform_real_distribution<> dis(0.0, 1.0);
    vector<vector<vector<double>>> weights(M, vector<vector<double>>(M, vector<double>(num_features)));
    for (int r = 0; r < M; ++r)
        for (int c = 0; c < M; ++c)
            for (int f = 0; f < num_features; ++f)
                weights[r][c][f] = dis(gen);
                
    vector<double> quantization_errors;
    
    // 4. Main Training Loop
    cout << "Starting training...\n";
    for (int t = 0; t < T; ++t) {
        double alpha = alpha0 * exp(-(double)t / T);
        double sigma = sigma0 * exp(-(double)t / T);
        double error_epoch = 0.0;
        
        for (int i = 0; i < num_samples; ++i) {
            // Competitive Phase: Find the Best Matching Unit (BMU)
            double min_dist = 1e9;
            int bmu_r = 0, bmu_c = 0;
            
            for (int r = 0; r < M; ++r) {
                for (int c = 0; c < M; ++c) {
                    double dist = 0.0;
                    for (int f = 0; f < num_features; ++f) {
                        double diff = data[i][f] - weights[r][c][f];
                        dist += diff * diff;
                    }
                    if (dist < min_dist) {
                        min_dist = dist;
                        bmu_r = r;
                        bmu_c = c;
                    }
                }
            }
            error_epoch += sqrt(min_dist);
            
            // Cooperative and Adaptation Phase: Update weights
            for (int r = 0; r < M; ++r) {
                for (int c = 0; c < M; ++c) {
                    double dist_grid = (r - bmu_r)*(r - bmu_r) + (c - bmu_c)*(c - bmu_c);
                    double h = exp(-dist_grid / (2.0 * sigma * sigma));
                    for (int f = 0; f < num_features; ++f) {
                        weights[r][c][f] += alpha * h * (data[i][f] - weights[r][c][f]);
                    }
                }
            }
        }
        quantization_errors.push_back(error_epoch / num_samples);
    }
    
    // 5. Export Results for Python Evaluation
    ofstream fw("weights.csv");
    for (int r = 0; r < M; ++r) {
        for (int c = 0; c < M; ++c) {
            for (int f = 0; f < num_features; ++f) {
                fw << weights[r][c][f] << (f == num_features - 1 ? "" : ",");
            }
            fw << "\n";
        }
    }
    fw.close();
    
    ofstream fe("errors.csv");
    for (double err : quantization_errors) fe << err << "\n";
    fe.close();
    
    ofstream fb("bmus.csv");
    for (int i = 0; i < num_samples; ++i) {
        double min_dist1 = 1e9, min_dist2 = 1e9;
        int bmu1_r = 0, bmu1_c = 0, bmu2_r = 0, bmu2_c = 0;
        
        for (int r = 0; r < M; ++r) {
            for (int c = 0; c < M; ++c) {
                double dist = 0.0;
                for (int f = 0; f < num_features; ++f) {
                    double diff = data[i][f] - weights[r][c][f];
                    dist += diff * diff;
                }
                if (dist < min_dist1) {
                    min_dist2 = min_dist1;
                    bmu2_r = bmu1_r; bmu2_c = bmu1_c;
                    min_dist1 = dist;
                    bmu1_r = r; bmu1_c = c;
                } else if (dist < min_dist2) {
                    min_dist2 = dist;
                    bmu2_r = r; bmu2_c = c;
                }
            }
        }
        fb << bmu1_r << "," << bmu1_c << "," << bmu2_r << "," << bmu2_c << "\n";
    }
    fb.close();
    
    cout << "Training successful. Files generated for visualization.\n";
    return 0;
}
