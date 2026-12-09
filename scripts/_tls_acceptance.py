"""Ephemeral acceptance certificates only; never runtime certificate provisioning."""
from pathlib import Path
import shutil
import subprocess


def certificates(directory):
    openssl=shutil.which('openssl')
    if not openssl:raise RuntimeError('Explicit TLS acceptance tooling requires openssl')
    root=Path(directory);root.mkdir(parents=True,exist_ok=True)
    def run(*args):subprocess.run([openssl,*map(str,args)],cwd=root,check=True,capture_output=True,timeout=15)
    # LibreSSL and OpenSSL have different defaults for key parameter encoding.
    for name in ('ca', 'server', 'client'):
        run('ecparam', '-name', 'prime256v1', '-param_enc', 'named_curve',
            '-genkey', '-noout', '-out', name + '.key')
    run('req','-x509','-new','-sha256','-key','ca.key','-subj','/CN=NIL-Test-CA','-days','1','-out','ca.crt',
        '-addext','basicConstraints=critical,CA:TRUE',
        '-addext','keyUsage=critical,keyCertSign,cRLSign',
        '-addext','subjectKeyIdentifier=hash')
    for name,usage in [('server','serverAuth'),('client','clientAuth')]:
        run('req','-new','-key',name+'.key','-subj','/CN='+('localhost' if name=='server' else 'authorized-client'),'-out',name+'.csr')
        extension=root/(name+'.ext')
        extension.write_text('basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature\n'
                             'subjectKeyIdentifier=hash\nauthorityKeyIdentifier=keyid:always\n'
                             f'extendedKeyUsage={usage}\n' +
                             ('subjectAltName=DNS:localhost,IP:127.0.0.1\n' if name=='server' else ''))
        run('x509','-req','-sha256','-in',name+'.csr','-CA','ca.crt','-CAkey','ca.key','-CAcreateserial','-days','1','-extfile',extension,'-out',name+'.crt')
    return root
