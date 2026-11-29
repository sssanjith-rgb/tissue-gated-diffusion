% This file adds the project folders to the search path so MATLAB can find every helper by name.
% It matters because without this step the scripts cannot call the core functions at all.
% setup_project_paths.m
% Run once per MATLAB session (or add to startup) so the organized layout
% works: the diagnostic and benchmark scripts call the core functions by
% name, and MATLAB only finds them if every subfolder is on the path.
% Usage:  >> setup_project_paths
function setup_project_paths()
    here = fileparts(mfilename('fullpath'));
% Add this folder and every subfolder to the path, so the core functions are found by name.
    addpath(genpath(here));
    fprintf('Tissue-Gated Diffusion project paths added:\n  %s\n', here);
end
