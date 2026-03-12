% predict_image.m - Image-to-mask inference using trained corrosion classifier
%
% Usage:
%   predict_image('path/to/image.png', 'path/to/model.onnx', 'output_dir')

function predict_image(image_path, model_path, output_dir)
    %% Configuration
    if nargin < 3 || isempty(output_dir)
        output_dir = pwd;
    end
    
    mkdir(output_dir);
    
    fprintf('=== Corrosion Pixel Classification Inference ===\n');
    fprintf('Image: %s\n', image_path);
    fprintf('Model: %s\n', model_path);
    
    %% Load image
    fprintf('Loading image...\n');
    img = imread(image_path);
    if size(img, 3) == 4
        img = img(:, :, 1:3); % Remove alpha channel
    end
    
    [height, width, ~] = size(img);
    num_pixels = height * width;
    fprintf('Image size: %dx%d (%d pixels)\n', height, width, num_pixels);
    
    %% Convert to color features
    fprintf('Converting to color features...\n');
    features = extract_color_features(img);
    
    %% Load ONNX model and run inference
    fprintf('Running inference...\n');
    predictions = run_onnx_inference(features, model_path);
    
    %% Reshape predictions to image
    mask = reshape(predictions, height, width);
    
    %% Save outputs
    fprintf('Saving outputs...\n');
    
    % Save mask as PNG (each pixel = class index)
    mask_uint8 = uint8(mask - 1); % 0-indexed for storage
    imwrite(mask_uint8, fullfile(output_dir, 'mask.png'));
    fprintf('Mask saved to %s\n', fullfile(output_dir, 'mask.png'));
    
    % Create and save overlay
    overlay = create_overlay(img, mask);
    imwrite(overlay, fullfile(output_dir, 'overlay.png'));
    fprintf('Overlay saved to %s\n', fullfile(output_dir, 'overlay.png'));
    
    % Compute and save statistics
    stats = compute_pixel_stats(mask);
    save_json(fullfile(output_dir, 'stats.json'), stats);
    fprintf('Statistics saved to %s\n', fullfile(output_dir, 'stats.json'));
    
    % Print summary
    fprintf('\n=== Prediction Summary ===\n');
    class_names = {'H', 'C1', 'C2', 'C3', 'C4'};
    for i = 1:5
        fprintf('  %s: %d pixels (%.2f%%)\n', class_names{i}, ...
            stats.(class_names{i}).count, stats.(class_names{i}).percentage);
    end
end

function features = extract_color_features(img)
    % Convert RGB to Lab and HSV
    img_double = im2double(img);
    
    % RGB to Lab
    lab = rgb2lab(img_double);
    L = lab(:, :, 1);
    a = lab(:, :, 2);
    b = lab(:, :, 3);
    
    % RGB to HSV
    hsv = rgb2hsv(img_double);
    H = hsv(:, :, 1) * 360; % Convert to degrees
    S = hsv(:, :, 2) * 100; % Convert to percentage
    V = hsv(:, :, 3) * 100; % Convert to percentage
    
    % Compute delta (color difference from neutral gray)
    % Delta = sqrt(a^2 + b^2) in Lab space
    delta = sqrt(a.^2 + b.^2);
    
    % Normalize all features to [0, 1] using the same ranges as training
    % L: 0-100, a: -128 to 127, b: -128 to 127
    % H: 0-360, S: 0-100, V: 0-100, delta: 0-100 (approx max)
    
    features = zeros([], 7, 'single');
    features(:, 1) = L(:) / 100;                    % L
    features(:, 2) = (a(:) + 128) / 255;            % a normalized
    features(:, 3) = (b(:) + 128) / 255;            % b normalized
    features(:, 4) = H(:) / 360;                    % H
    features(:, 5) = S(:) / 100;                    % S
    features(:, 6) = V(:) / 100;                    % V
    features(:, 7) = delta(:) / 100;                % delta (assuming max ~100)
end

function predictions = run_onnx_inference(features, model_path)
    % Batch inference with configurable chunk size
    batch_size = 10000;
    num_samples = size(features, 1);
    predictions = zeros(num_samples, 1);
    
    % Try to use ONNX Runtime via Python if available
    try
        % Create temporary files for batch processing
        temp_dir = tempdir;
        
        for start_idx = 1:batch_size:num_samples
            end_idx = min(start_idx + batch_size - 1, num_samples);
            batch = features(start_idx:end_idx, :);
            
            % Save batch to temp file
            batch_file = fullfile(temp_dir, sprintf('batch_%d.csv', start_idx));
            writematrix(batch, batch_file);
            
            % Run Python inference script
            result_file = fullfile(temp_dir, sprintf('result_%d.csv', start_idx));
            python_script = fullfile(fileparts(mfilename('fullpath')), 'onnx_inference.py');
            
            if exist(python_script, 'file')
                system(sprintf('python "%s" "%s" "%s" "%s"', ...
                    python_script, model_path, batch_file, result_file));
                
                % Load results
                batch_preds = readmatrix(result_file);
                predictions(start_idx:end_idx) = batch_preds;
                
                % Cleanup
                delete(batch_file);
                delete(result_file);
            else
                error('ONNX inference script not found. Please ensure onnx_inference.py exists.');
            end
            
            fprintf('  Processed %d/%d pixels\r', end_idx, num_samples);
        end
        fprintf('\n');
        
    catch ME
        error('ONNX inference failed: %s', ME.message);
    end
end

function overlay = create_overlay(img, mask)
    % Create color legend for classes
    % H=Green, C1=Yellow, C2=Orange, C3=Red, C4=Dark Red
    colors = [
        0, 255, 0;      % H - Green
        255, 255, 0;    % C1 - Yellow
        255, 165, 0;    % C2 - Orange
        255, 0, 0;      % C3 - Red
        139, 0, 0       % C4 - Dark Red
    ];
    
    [height, width] = size(mask);
    overlay = double(img);
    alpha = 0.5; % Blending factor
    
    for c = 1:5
        class_mask = (mask == c);
        for ch = 1:3
            channel = overlay(:, :, ch);
            channel(class_mask) = ...
                (1 - alpha) * channel(class_mask) + alpha * colors(c, ch);
            overlay(:, :, ch) = channel;
        end
    end
    
    overlay = uint8(min(max(overlay, 0), 255));
end

function stats = compute_pixel_stats(mask)
    class_names = {'H', 'C1', 'C2', 'C3', 'C4'};
    total_pixels = numel(mask);
    
    for i = 1:5
        count = sum(mask(:) == i);
        stats.(class_names{i}) = struct(...
            'count', count, ...
            'percentage', 100 * count / total_pixels);
    end
end

function save_json(path, data)
    % Simple JSON saver
    fid = fopen(path, 'w');
    json_str = struct_to_json(data);
    fwrite(fid, json_str);
    fclose(fid);
end

function json_str = struct_to_json(s, indent_level)
    if nargin < 2
        indent_level = 0;
    end
    
    indent = repmat('  ', 1, indent_level);
    next_indent = repmat('  ', 1, indent_level + 1);
    
    if isstruct(s)
        fields = fieldnames(s);
        pairs = {};
        for i = 1:length(fields)
            key = fields{i};
            value = s.(key);
            value_str = struct_to_json(value, indent_level + 1);
            pairs{end+1} = sprintf('%s"%s": %s', next_indent, key, value_str);
        end
        json_str = ['{', newline, strjoin(pairs, [',', newline]), newline, indent, '}'];
    elseif isnumeric(s)
        if isscalar(s)
            json_str = num2str(s);
        else
            arr_str = arrayfun(@(x) num2str(x), s, 'UniformOutput', false);
            json_str = ['[', strjoin(arr_str, ', '), ']'];
        end
    else
        json_str = 'null';
    end
end
