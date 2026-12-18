%% Export P3 calibration.mat to plain numeric arrays for Python
%
% WHAT YOU NEED FIRST
% -------------------
% 1. MATLAB with Computer Vision Toolbox installed and licensed.
% 2. A MATLAB version compatible with the file (same major release as the one
%    that created calibration.mat is safest).
% 3. After load(), variables must be real objects:
%      back  -> fisheyeParameters  (see MappingCoefficients / DistortionCenter in
%               https://www.mathworks.com/help/vision/ref/fisheyeparameters.html )
%      front, left, right -> cameraParameters
%    If you still see uint32 instead, the toolbox/objects did not load; fix
%    installation/version before running this script.
%
% WHAT THIS SCRIPT DOES
% ---------------------
% Reads Intrinsics from back (fisheyeIntrinsics: MappingCoefficients, DistortionCenter,
% ImageSize, StretchMatrix per
% https://www.mathworks.com/help/vision/ref/fisheyeintrinsics.html ).
% Reads K, distortions, and ImageSize from each cameraParameters.
% Saves only double arrays to calibration_plain.mat (MATLAB v7) so SciPy can read them.
%
% USAGE
% -----
% Place this file under Code/calibration/, then press F5 in MATLAB, or:
%   run('.../Code/calibration/export_calibration_plain.m')
% Override paths below if your layout differs.

here = fileparts(mfilename('fullpath'));

calibIn = fullfile(here, 'calibration.mat');
calibOut = fullfile(here, 'calibration_plain.mat');

fprintf('Input:  %s\n', calibIn);
fprintf('Output: %s\n', calibOut);

if exist(calibIn, 'file') ~= 2
    error('Calibration file not found: %s', calibIn);
end

data = load(calibIn);
req = {'back', 'front', 'left', 'right'};
for i = 1:numel(req)
    if ~isfield(data, req{i})
        error('calibration.mat is missing variable "%s".', req{i});
    end
end

back = data.back;
if ~isa(back, 'fisheyeParameters')
    error(['Variable back is class "%s" (expected fisheyeParameters). ', ...
        'You likely need Computer Vision Toolbox or a matching MATLAB version.'], class(back));
end

fi = back.Intrinsics;
back_mapping_coefficients = fi.MappingCoefficients;
back_distortion_center = fi.DistortionCenter;
back_image_size = fi.ImageSize;
back_stretch_matrix = fi.StretchMatrix;

front = data.front;
left = data.left;
right = data.right;
camNames = {'front', 'left', 'right'};
for k = 1:numel(camNames)
    nm = camNames{k};
    cp = data.(nm);
    if ~isa(cp, 'cameraParameters')
        error('Variable %s is class "%s" (expected cameraParameters).', nm, class(cp));
    end
end

front_K = cp_get_K(front);
left_K = cp_get_K(left);
right_K = cp_get_K(right);

front_radial_distortion = rowvec(front.RadialDistortion);
left_radial_distortion = rowvec(left.RadialDistortion);
right_radial_distortion = rowvec(right.RadialDistortion);

front_tangential_distortion = rowvec_or_zero(front.TangentialDistortion);
left_tangential_distortion = rowvec_or_zero(left.TangentialDistortion);
right_tangential_distortion = rowvec_or_zero(right.TangentialDistortion);

front_image_size = front.ImageSize;
left_image_size = left.ImageSize;
right_image_size = right.ImageSize;

save( calibOut, ...
    'back_mapping_coefficients', 'back_distortion_center', 'back_image_size', 'back_stretch_matrix', ...
    'front_K', 'front_radial_distortion', 'front_tangential_distortion', 'front_image_size', ...
    'left_K', 'left_radial_distortion', 'left_tangential_distortion', 'left_image_size', ...
    'right_K', 'right_radial_distortion', 'right_tangential_distortion', 'right_image_size', ...
    '-v7');

fprintf('Wrote plain calibration: %s\n', calibOut);

%% --- Local functions (R2016b+ scripts) ---
function Kmat = cp_get_K(cp)
    if isprop(cp, 'K') && ~isempty(cp.K)
        Kmat = cp.K;
    elseif isprop(cp, 'IntrinsicMatrix') && ~isempty(cp.IntrinsicMatrix)
        % R2022b: K is the transpose of legacy IntrinsicMatrix
        Kmat = cp.IntrinsicMatrix';
    else
        error('cameraParameters: could not read K or IntrinsicMatrix.');
    end
end

function v = rowvec(x)
    v = double(x(:).');
end

function v = rowvec_or_zero(x)
    if isempty(x)
        v = zeros(1, 2);
    else
        v = rowvec(x);
    end
end
