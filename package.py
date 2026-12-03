from pathlib import Path
import hashlib,csv,re,zipfile,json,sys,uuid,subprocess
def hashfile(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def paths():
 return sorted(p for p in Path('.').rglob('*') if p.is_file() and '.git' not in p.parts and '.venv' not in p.parts and not any(x.startswith(('_qa','_replay','__pycache__')) for x in p.parts)
  and p.as_posix() not in ('manifest/FILE_INDEX.csv','manifest/SHA256SUMS.txt','manifest/CLEAN_TEST.txt'))
def build():
 out=Path('manifest');out.mkdir(exist_ok=True)
 inventory={r['path']:r for r in csv.DictReader(open('PUBLICATION_CANDIDATE_INVENTORY.csv',encoding='utf8'))}
 files=paths(); checks=[]
 with (out/'FILE_INDEX.csv').open('w',newline='',encoding='utf8') as f:
  w=csv.writer(f);w.writerow(['path','bytes','sha256','source_member','purpose','necessity'])
  for p in files:
   n=p.as_posix();h=hashfile(p);old=inventory.get(n,{})
   if p.suffix in ('.py','.md','.json','.csv','.txt','.svg'):
    b=p.read_bytes()
    if re.search(rb'(?i)[A-Z]:[\\/](?:Users|Documents|Downloads)|(?:sk-[A-Za-z0-9_-]{24,}|ghp_[A-Za-z0-9]{25,}|-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----)',b):raise ValueError(('privacy scan',n))
   assert not re.search(r'(?i)(?:^|[/_.-])(?:v9[._]?[234]|psm[0-9_-])',n),n
   w.writerow([n,p.stat().st_size,h,old.get('source_member','DOI candidate assembly or source noted in docs'),old.get('purpose','verification, evidence or editorial metadata'),old.get('necessity','candidate support')])
   checks.append(f'{h}  {n}')
 (out/'SHA256SUMS.txt').write_text('\n'.join(checks+[f"{hashfile(out/'FILE_INDEX.csv')}  manifest/FILE_INDEX.csv"])+'\n')
 name=Path('../V9_V91_DOI_RELEASE_CANDIDATE.zip')
 with zipfile.ZipFile(name,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
  for p in files+[out/'FILE_INDEX.csv',out/'SHA256SUMS.txt']:
   z.write(p,p.as_posix())
  if (out/'CLEAN_TEST.txt').exists():z.write(out/'CLEAN_TEST.txt','manifest/CLEAN_TEST.txt')
 Path(str(name)+'.sha256').write_text(hashfile(name)+'  '+name.name+'\n')
 print(len(files),sum(p.stat().st_size for p in files),name.stat().st_size,flush=True)
def clean():
 name=Path('../V9_V91_DOI_RELEASE_CANDIDATE.zip')
 d=Path('../_doi_clean_'+uuid.uuid4().hex[:8]);d.mkdir()
 with zipfile.ZipFile(name) as z:
  assert z.testzip() is None
  z.extractall(d)
 logs=[]
 for args in (['scripts/verify_release.py'],['scripts/verify_rev519.py','--render']):
  p=subprocess.run([sys.executable,'-B',*args],cwd=d,capture_output=True,text=True)
  print(p.stdout,flush=True)
  if p.returncode:
   print(p.stderr,flush=True)
   p.check_returncode()
  logs.append(p.stdout)
 Path('manifest/CLEAN_TEST.txt').write_text('Candidate SHA256 '+hashfile(name)+'\nFresh extracted working copy.\n'+''.join(logs),encoding='utf8')
if __name__=='__main__':{'build':build,'clean':clean}[sys.argv[1]]()
