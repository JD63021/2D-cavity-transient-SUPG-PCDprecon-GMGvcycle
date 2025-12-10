%% generate_pvd_window.m
% Generates a PVD for a specific file window (e.g., 51 to 150).
clear; clc;

% --- Configuration ---
file_prefix = 'nst_2d_opt_bdf2_Re10000_'; 
pvd_name    = 'ns_2d_Re10000_window.pvd';
dt          = 0.025;

% MATCH YOUR ACTUAL FILES HERE
file_start  = 156;    
file_end    = 550;   

% Time Option
% true  = Animation starts at t=0.0s (File 51 -> t=0.0)
% false = Animation keeps original time (File 51 -> t=5.1)
shift_time_to_zero = true; 

fprintf('Generating PVD: %s\n', pvd_name);
fprintf('File Range    : %04d to %04d\n', file_start, file_end);

fid = fopen(pvd_name, 'w');
if fid == -1, error('Cannot write file.'); end

fprintf(fid, '<?xml version="1.0"?>\n');
fprintf(fid, '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">\n');
fprintf(fid, '  <Collection>\n');

count = 0;
for file_num = file_start:file_end
    
    % Construct filename
    vtu_file = sprintf('%s%04d.vtu', file_prefix, file_num);
    
    if exist(vtu_file, 'file')
        % Calculate Time
        if shift_time_to_zero
            current_time = (file_num - file_start) * dt; % Starts at 0.0
        else
            current_time = file_num * dt;                % Starts at 5.1
        end
        
        fprintf(fid, '    <DataSet timestep="%.4f" group="" part="0" file="%s"/>\n', ...
                current_time, vtu_file);
        count = count + 1;
    else
        fprintf('Warning: Missing file %s (skipped)\n', vtu_file);
    end
end

fprintf(fid, '  </Collection>\n');
fprintf(fid, '</VTKFile>\n');
fclose(fid);

fprintf('Done. Added %d frames.\n', count);