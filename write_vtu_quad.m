
function write_vtu_quad(filename, points, conn, fields)
    n_pts = size(points,1); n_cells = size(conn,1);
    fid = fopen(filename, 'w');
    fprintf(fid, '<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian">\n');
    fprintf(fid, '  <UnstructuredGrid>\n');
    fprintf(fid, '    <Piece NumberOfPoints="%d" NumberOfCells="%d">\n', n_pts, n_cells);
    fprintf(fid, '      <Points>\n        <DataArray type="Float32" NumberOfComponents="3" format="ascii">\n');
    fprintf(fid, '          %.6f %.6f %.6f\n', points');
    fprintf(fid, '        </DataArray>\n      </Points>\n');
    fprintf(fid, '      <Cells>\n        <DataArray type="Int32" Name="connectivity" format="ascii">\n');
    fprintf(fid, '          %d %d %d %d\n', conn');
    fprintf(fid, '        </DataArray>\n        <DataArray type="Int32" Name="offsets" format="ascii">\n');
    fprintf(fid, '          %d\n', (4:4:4*n_cells));
    fprintf(fid, '        </DataArray>\n        <DataArray type="UInt8" Name="types" format="ascii">\n');
    fprintf(fid, '          %d\n', 9*ones(1,n_cells)); 
    fprintf(fid, '        </DataArray>\n      </Cells>\n');
    fprintf(fid, '      <PointData Scalars="pressure" Vectors="velocity">\n');
    fprintf(fid, '        <DataArray type="Float32" Name="velocity" NumberOfComponents="3" format="ascii">\n');
    fprintf(fid, '          %.6f %.6f %.6f\n', fields.velocity');
    fprintf(fid, '        </DataArray>\n');
    fprintf(fid, '        <DataArray type="Float32" Name="pressure" format="ascii">\n');
    fprintf(fid, '          %.6f\n', fields.pressure');
    fprintf(fid, '        </DataArray>\n      </PointData>\n');
    fprintf(fid, '    </Piece>\n  </UnstructuredGrid>\n</VTKFile>\n');
    fclose(fid);
end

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

