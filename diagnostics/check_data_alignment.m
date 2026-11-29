% This file checks that the three response files fit together in shape and size.
% It matters because a wrong row or column count would make every later result wrong.
% Checks that the three response files line up with each other.
% It reads the shapes and a few sample values, then reports what it found.
% Run this first when the data looks wrong.
% Structural audit only; numeric files cannot prove gene identity ordering.
clear; clc; dataDir='../data_real';
expectedRows=326; expectedCols=69563; totalRows=0; report=cell(3,1);
% This part reads each of the three files one at a time and counts its rows and columns.
% It also looks for bad numbers and notes the smallest and largest values it finds.
for k=1:3
 fpath=fullfile(dataDir,sprintf('perturbation_responses_part%d.csv',k));
 fid=fopen(fpath,'r'); assert(fid>=0,'Cannot open %s',fpath);
 rows=0; cols=NaN; bad=0; lo=Inf; hi=-Inf;
 while true
  line=fgetl(fid); if ~ischar(line), break; end
  rows=rows+1; vals=sscanf(line,'%f,');
  if isempty(vals), bad=bad+1; continue; end
  if isnan(cols), cols=numel(vals); end
  if numel(vals)~=cols, bad=bad+1; end
  bad=bad+sum(~isfinite(vals)); lo=min(lo,min(vals)); hi=max(hi,max(vals));
 end
 fclose(fid); totalRows=totalRows+rows; report{k}={fpath,rows,cols,bad,lo,hi};
end
% This part reads the list of experiments and checks that its size fits the response files.
% It also checks that each experiment name shows up only once.
meta=readtable(fullfile(dataDir,'metadata.csv'));
assert(height(meta)==expectedCols,'Metadata row count does not match response columns');
assert(numel(unique(string(meta.Exp_ID)))==height(meta),'Exp_ID is not unique');
assert(totalRows==978,'Expected 978 stacked response rows; found %d',totalRows);
% This part prints what was found for each file and stops if any count is wrong.
% It makes sure each file has the right number of rows and columns and no bad numbers.
for k=1:3
 r=report{k}; disp(string(r{1})+": rows="+r{2}+' columns='+r{3}+' invalid='+r{4}+' min='+r{5}+' max='+r{6});
 assert(r{2}==expectedRows,'Part row count mismatch'); assert(r{3}==expectedCols,'Part column count mismatch'); assert(r{4}==0,'Invalid numeric data found');
end
% This part prints a short count of drugs and cells and organs in the list.
% It then says if the whole shape check passed and warns that the files alone cannot prove the gene order.
disp("Metadata rows="+height(meta)+" unique Exp_ID="+numel(unique(string(meta.Exp_ID)))+" drugs="+numel(unique(string(meta.Drug_ID)))+" cells="+numel(unique(string(meta.Cell_Line)))+" organs="+numel(unique(string(meta.Organ_System))));
disp('STRUCTURE PASS: response matrix is 978 x 69563; metadata count matches.');
disp('ALIGNMENT UNPROVEN: numeric CSVs lack row gene IDs and column experiment IDs; preprocessing order keys are needed.');
