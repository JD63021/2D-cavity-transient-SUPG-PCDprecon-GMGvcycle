function write_pvd(pvd_filename, pvd_data)
    fid_pvd = fopen(pvd_filename, 'w');
    fprintf(fid_pvd, '<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">\n');
    fprintf(fid_pvd, '  <Collection>\n');
    for i = 1:length(pvd_data)
        fprintf(fid_pvd, '    <DataSet timestep="%.4f" group="" part="0" file="%s"/>\n', pvd_data{i}.time, pvd_data{i}.file);
    end
    fprintf(fid_pvd, '  </Collection>\n</VTKFile>\n');
    fclose(fid_pvd);
end
