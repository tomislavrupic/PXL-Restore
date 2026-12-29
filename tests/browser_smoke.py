"""Optional Chromium playback and export test. All audio stays on loopback."""
from pathlib import Path
import tempfile, os, sys, threading
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from start import Mixer, ThreadingHTTPServer, Session
from session import RATE, clock
from bench.preview import render
from test_pair import scene
from playwright.sync_api import sync_playwright
import numpy as np, soundfile as sf
from contextlib import contextmanager

@contextmanager
def serve(src):
    with ThreadingHTTPServer(('127.0.0.1',0),Mixer) as server:
        server.source=src
        t=threading.Thread(target=server.serve_forever,daemon=True);t.start()
        try: yield f'http://127.0.0.1:{server.server_port}/'
        finally:server.shutdown()

def check(browser,s,kind):
    with serve(s) as url:
        p=browser.new_page(viewport={'width':1050,'height':1000})
        errors=[]
        p.on('pageerror',lambda e: errors.append(str(e)))
        p.on('console',lambda msg:print('console',msg.text[:95]) if msg.type=='error' else None)
        p.set_default_timeout(12000)
        def wait_browser(expr):
            for i in range(80):
                if p.evaluate(expr):return
                p.wait_for_timeout(100)
            raise AssertionError([expr,errors,p.locator("#status").text_content()])
        p.goto(url)
        assert not errors,errors
        print(kind,p.title(),p.locator('#status').text_content())
        if kind=='pair':
            assert p.locator('.strip:visible').count()==3
            assert p.locator('#music').is_hidden()
            p.click('#prev')
            assert p.evaluate("weights()[1]===1")
            p.click('#diff')
            assert p.evaluate("weights()[8]===1 && weights()[0]===-1")
            p.click('#diff')
            p.click('text=Flat')
            assert p.evaluate("weights()[2]===1 && weights()[4]===1")
            p.get_by_role('button',name='Restore',exact=True).click()
        else:
            assert p.locator('.strip').count()==4
        p.click('#play')
        wait_browser('span.length>0 && now()>100')
        p.click('#play')
        if kind=='private':
            p.click('#testE')
            wait_browser('trialNodes.length>0')
            p.click('#before');p.click('#mixview')
            p.select_option('#take',index=3)
            p.click('#play');wait_browser('span.length>0 && now()>from')
            p.click('#play')
        else:
            if kind!='pair':p.click('#mono')
            p.locator('.strip button').first.click()
            p.click('#save')
            p.locator('#download').wait_for(state='visible',timeout=30000)
            with p.expect_download() as job:p.click('#download')
            out=job.value.path()
            data,sr=sf.read(out,always_2d=True)
            assert sr==RATE and data.shape==(s.info["N"],2)
            if kind=='pair':
                ref=np.repeat(sf.read(s.path.parent/'mix.wav',always_2d=True)[0],2,axis=1)
                assert clock(out)==clock(s.path)
            else:
                ref=s._read(0,s.info["N"])
            err=np.max(abs(data-ref))
            print(kind,'print',data.shape,'max error',err)
            assert err<=(1.6 if kind=='pair' else 1.05)/8388608.
            p.set_viewport_size({'width':393,'height':850})
            assert p.evaluate('innerWidth>=document.documentElement.scrollWidth')
        assert not errors,errors
        p.close()
        print('Passed',kind,flush=True)
with sync_playwright() as pw:
    browser=pw.chromium.launch(executable_path=os.getenv('PXL_BROWSER'),headless=True,args=['--autoplay-policy=no-user-gesture-required','--disable-gpu'])
    with tempfile.TemporaryDirectory() as td:
        check(browser,Session(),'demo')
        file=Path(td)/'test.wav'
        sf.write(file,np.random.default_rng(42).normal(0,.02,(17*RATE,2)),RATE,subtype='PCM_24')
        check(browser,Session(file),'wav')
        src=scene(Path(td),17*RATE+13)
        folder=Path(td)/'pair'
        render(src,None,('Boom','Close'),(1,12),(0,1),folder)
        check(browser,Session(stems=folder),'pair')
        if os.getenv('PXL_ARCHIVE'):
            check(browser, Session(Path(os.environ['PXL_ARCHIVE'])), 'private')
    browser.close()
