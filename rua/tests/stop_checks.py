"""停止安全回归。内存传输，使用原生驱动和控制台逻辑，不连接硬件、HTTP 或模型服务。"""
import io, json, time, threading, sys, contextlib
from types import SimpleNamespace as NS
from unittest.mock import Mock
from rua import llm, console
from rua.agent import Agent
from rua.tests.test_mapview import MapTools
from rua.robot import Blocked, Interrupted
from rua.link import LinkError
from rua.native.robot import NativeRobot

def wait(ev):
    assert ev.wait(4), "sync timeout"
def join(t):
    t.join(4)
    assert not t.is_alive(), "thread still busy"
def until(f):
    end = time.monotonic()+3
    while not f():
        assert time.monotonic()<end, "condition timeout"
        time.sleep(.002)
def tool(key, name="go_to"):
    args={"target":key} if key else {}
    item=dict(id="c", type="function",function=dict(name=name,arguments=json.dumps(args)))
    return dict(message=dict(role="assistant",content="",tool_calls=[item]),stop="tool_calls",
                calls=[dict(id="c",name=name,args=args)],text="")
def openai():
    m=llm.OpenAICompatible(dict(model="qwen",api_key_env="",base_url="http://localhost"))
    m.send=Mock(side_effect=AssertionError("no network"))
    return m

class Case:
    def __init__(self):
        t=MapTools()
        t.setUp()
        self.t=t
        from rua.skills import Skills
        t.config["vggt"]["enabled"]=False
        r,h=t.r,t.h
        s=Skills(h, Mock())
        s.scene=t.scene
        self.r,self.s,self.h=r,s,h
        self.m=openai()
        self.a=Agent(s,self.m)
        self.server=NS(agent=self.a,harness=h,skills=s,events=h.events,sim=True,walker=None,
                       token="in-memory",walk_lock=threading.Lock(),robot=r)
        self.server.stop=lambda:console.Console.stop(self.server)
        self.trace=[]
        self.nav=[]
        r.pause=Mock(side_effect=lambda:self.trace.append("pause"))
        r.retarget=Mock(return_value={"retargeted":True})
        r.settle=Mock(return_value=True)
        r.status.update(posture="standing",sport_enabled=True)
        s.scene.data["places"]=[dict(id="p1",name="前台",x=2.,y=1.,yaw=0.),
                                dict(id="p2",name="出口",x=3.,y=1.,yaw=0.),
                                dict(id="p3",name="车位",x=4.,y=1.,yaw=0.)]
        self.move=self.arrive
        def go(x,y,a,**kw):
            self.nav.append(int(x))
            self.trace.append("goto"+str(int(x)))
            return self.move(x,y,a)
        r.goto=Mock(side_effect=go)
    def arrive(self,x,y,a):
        self.r.track(dict(x=x,y=y,yaw=a))
        return dict(stopped=True,error_m=0.,pose=(x,y,a))
    def post(self,text=None,sel=None):
        raw=json.dumps(sel or (dict(text=text) if text else {})).encode()
        result=[]
        req=NS(server=self.server,path="/api/navigate" if sel else "/api/message" if text else "/api/stop",
               rfile=io.BytesIO(raw),valid=lambda:True,headers={"Content-Length":str(len(raw)),"X-RUA":"in-memory"},
               send_json=lambda data,status=200:result.append((status,data)))
        console.Handler.do_POST(req)
        self.reply = result[0][1]
        return result[0][0]
    def messages(self,kind):
        return [e.get("text") or e.get("summary") or e.get("name") for e in self.h.events.queue if e["type"]==kind]
    def task(self,text):
        assert self.post(text)==200
        join(self.a.thread)
    def __enter__(self):
        return self
    def __exit__(self,*args):
        if not self.t.doCleanups():raise RuntimeError("fixture cleanup")

def stop_plan():
    for stop in [None,"停"]:
        with Case() as c:
            active,planning,release=[threading.Event() for _ in range(3)]
            def go(x,y,a):
                if x==2:
                    active.set()
                    wait(c.r.halt)
                    c.r.check_halt()
                return c.arrive(x,y,a)
            c.move=go
            base=c.r.plan
            def plan(x,y):
                if x==3 and not planning.is_set():
                    c.trace.append("plan3")
                    planning.set()
                    wait(release)
                return base(x,y)
            c.r.plan=plan
            assert c.post("去前台")==200
            wait(active)
            old=c.a.thread
            res=[]
            t=threading.Thread(target=lambda:res.append(c.post("改去出口")))
            t.start()
            wait(planning)
            assert c.post(stop)==200
            join(old)
            assert c.r.halt.is_set()
            release.set()
            join(t)
            join(c.a.thread)
            print("stop_plan",stop or "button",c.trace,res,"halt",c.r.halt.is_set(),"retarget",c.r.retarget.call_count,"say",c.messages("say"))
            assert c.nav==[2] and c.r.halt.is_set() and not c.r.retarget.called and res==[409]
            c.task("去出口")
            assert c.nav==[2,3]

def stop_queue():
    for stop in (None,"停"):
        with Case() as c:
            active,planning,release,queued=[threading.Event() for _ in range(4)]
            def go(x,y,a):
                if x==2:
                    active.set()
                    wait(c.r.halt)
                    c.r.check_halt()
                return c.arrive(x,y,a)
            c.move=go
            base=c.r.plan
            def plan(x,y):
                if x==3:
                    planning.set()
                    wait(release)
                    raise LinkError("规划已取消")
                return base(x,y)
            c.r.plan=plan
            assert c.post("去前台")==200
            wait(active)
            old=c.a.thread
            lock=c.server.walk_lock
            class Lock:
                def __enter__(self):
                    if lock.locked(): queued.set()
                    lock.acquire()
                def __exit__(self,*a):lock.release()
            c.server.walk_lock=Lock()
            out={}
            def request(q):
                try:out[q]=c.post(q)
                except Interrupted:out[q]="interrupted"
            first=threading.Thread(target=request,args=("改去出口",))
            first.start()
            wait(planning)
            second=threading.Thread(target=request,args=("去车位",))
            second.start()
            wait(queued)
            assert c.post(stop)==200
            join(old)
            release.set()
            join(first); join(second); join(c.a.thread)
            print("stop_queue",stop or "button",out,c.trace,"halt",c.r.halt.is_set())
            assert c.nav==[2] and c.r.halt.is_set() and out["去车位"]==409

def narrow():
    for kind in ("narrow","person","person_mixed","disconnect","timeout"):
        with Case() as c:
            c.m.turn=Mock(return_value=tool("p1"))
            c.m.inspect=Mock(return_value={"intent":"请狗移动"})
            def go(x,y,a):
                if kind=="narrow":
                    err=Blocked("窄处发现障碍，已停下",.37)
                    err.narrow=True
                    raise err
                if kind.startswith("person"):
                    if len(c.nav)==1 or kind=="person":
                        held.clear()
                        wait(held)
                        c.r.check_halt()
                    raise Blocked("人仍在原地")
                if kind=="disconnect":
                    c.r.online=False
                    raise LinkError("和狗的连接中断")
                raise TimeoutError("timeout")
            c.move=go
            if kind.startswith("person"):
                held=threading.Event()
                c.r.hold_for_review=lambda:(c.trace.append("hold"),held.set())
                c.s.config["watch"]["max_gap_s"]=0.
                c.s.vision.inspect=Mock(return_value=dict(see="人仍挡在正前方",stop=True,why="有人"))
            c.task("去前台")
            print("blocked",kind,c.trace,"model_turns",c.m.turn.call_count,c.messages("error")[-1:],c.messages("say")[-1:])
            assert c.nav==[2] and not c.m.turn.called
            reason=next(e.get("stop_reason") for e in c.h.events.queue if e["type"]=="tool_end" and not e["ok"])
            assert reason==("narrow_obstacle" if kind=="narrow" else "visual_obstacle" if kind.startswith("person") else "disconnected"), reason


def physical(c,ask="task"):
    from rua.__main__ import make_robot
    assert not c.t.config["robot"]["motion"]
    c.t.config["robot"]["motion"]=True  # exercise an unlocked real-parameter branch with in-memory transport only
    r=make_robot(c.t.config,False)
    assert not r.simulated and r.settings['motion']
    r.up=True
    r.heard=time.monotonic()
    r.status.update(c.r.status)
    r.track(dict(x=1.,y=1.,yaw=0.))
    r.call=Mock(side_effect=AssertionError("NO DEVICE"))
    r.refresh=lambda:r.status
    r.goto,r.photo,r.retarget,r.settle,r.pause=c.r.goto,c.r.photo,c.r.retarget,c.r.settle,c.r.pause
    r.plan=c.r.plan
    c.s.robot=c.r=c.h.robot=c.server.robot=r
    c.h.policy["confirm"]=ask
    c.server.sim=False

def real():
    from rua.config import DEFAULTS
    from rua.native import driver
    from rua.__main__ import make_robot
    d=driver.Driver(Mock(fake=False,loopback=False),None)
    assert not d.extras and not d.narrow_enabled and not DEFAULTS["robot"]["motion"]
    with Case() as c:
        physical(c)
        try:
            c.r.gesture("sit")
        except Exception as exc:
            from rua.native.robot import Unsupported
            assert isinstance(exc, Unsupported)
        else:
            raise AssertionError("真机动作默认未关闭")
        print("default",DEFAULTS["policy"]["confirm"],"motion",DEFAULTS["robot"]["motion"],"sim",c.r.simulated,
              "extras",getattr(d,"extras","absent"),"narrow",getattr(d,"narrow_enabled","absent"),
              "actions",sorted(getattr(driver,"ORIGINAL",driver.GESTURES)),"locked",d.locked())
        c.m.turn=Mock(return_value=dict(message=dict(role="assistant",content="询问模型"),calls=[],stop="stop",text="询问模型"))
        c.m.inspect=Mock(return_value={})
        assert c.post("去前台")==200
        until(lambda:c.h.approval or not c.a.lock.locked())
        print("route before confirmation","model.turn",c.m.turn.call_count,"pending",bool(c.h.approval),"goto",c.nav)
        assert not c.nav
        if c.h.approval:c.post()
        join(c.a.thread)
    for ask in ["none","task","each"]:
        with Case() as c:
            physical(c,ask)
            active=threading.Event()
            def go(x,y,a):
                active.set()
                wait(c.r.halt)
                c.r.check_halt()
            c.move=go
            data=c.s.scene.data
            selection=dict(kind="place",id="p1",scene=data["id"],map=data["map"],revision=1)
            assert c.post(sel=selection)==200
            until(lambda:c.h.approval or not c.a.lock.locked())
            assert c.h.approval and not c.nav, (c.messages("error"),c.nav)
            assert c.h.approve(c.h.approval["id"],True,"once")
            wait(active)
            for text in ("开灯","停下再坐下","去车位","坐下","你好","改去出口"):
                ret=c.post(text)
                assert ret==409 and c.reply["error"]=="正在执行，请先停止"
            assert c.post(sel=selection)==409 and c.reply["error"]=="正在执行，请先停止"
            assert not c.a.submit("把灯打开") and not c.r.pause.called
            stop=c.post("停")
            if not c.r.halt.is_set(): c.post()
            join(c.a.thread)
            print("busy",ask,"approved",c.nav,"change",ret,"retarget",c.r.retarget.call_count,"text_stop",stop)
            assert not c.r.retarget.called and ret==409 and stop==200 and c.nav==[2]

def real_retry():
    for ask in ("task","none","each"):
        with Case() as c:
            physical(c,ask)
            c.m.turn=Mock(return_value=tool("p1"))
            c.m.inspect=Mock(return_value={"intent":"请狗移动"})
            def go(*args):
                if len(c.nav)==1:
                    wait(held)
                    c.r.check_halt()
                raise Blocked("人仍在原地")
            c.move=go
            held=threading.Event()
            c.r.hold_for_review=lambda:(c.trace.append("hold"),held.set())
            c.s.config["watch"]["max_gap_s"]=0.
            c.s.vision.inspect=Mock(return_value=dict(see="人仍挡在正前方",stop=True,why="有人"))
            assert c.post("去前台")==200
            until(lambda:c.h.approval or not c.a.lock.locked())
            assert c.h.approval and not c.nav
            approved=c.h.approval["id"]
            assert c.h.approve(approved,True,"task")
            until(lambda:not c.a.lock.locked() or (c.h.approval or {}).get("id",approved)!=approved)
            again=bool(c.h.approval)
            if again:c.post()
            join(c.a.thread)
            print("real_retry",ask,"first scope=task","second_approval",again,"trace",c.trace,c.messages("error")[-1:])
            assert c.nav==[2] and not again and not c.m.turn.called and not c.h.task_ok
            assert c.post("去出口")==200
            until(lambda:c.h.approval)
            assert c.nav==[2] and c.h.approval["id"]!=approved
            c.post()
            join(c.a.thread)

def forecast():
    from rua.dispatch import Forecast
    for change in ("none","halt","offline","redirect","generation","revision","new_run","reconnect"):
        with Case() as c:
            c.s.begin("先去前台，再去出口")
            c.s.arrived="p1"
            c.m.turn=Mock(return_value=tool("p2"))
            f=Forecast(c.a,[],{"id":"fc"},"p1")
            until(lambda:f.result)
            if change=="halt": c.post("停")
            if change=="offline":c.r.online=False
            if change=="redirect":c.s.redirected={"key":"p3"}
            if change=="generation": c.s.scene.data["generation"]="new"
            if change=="revision": c.r.status["map_revision"]=9
            if change=="new_run":c.h.begin()
            if change=="reconnect":c.r.online=False; c.h.disconnect(); c.r.online=True
            value=f.take(c.s)
            print("take",change,bool(value),"goto",c.nav)
            assert bool(value)==(change=="none") and not c.nav

def pipeline():
    from rua.tests.test_watch import picture
    for mode in ("online","reconnect","stop"):
        with Case() as c:
            physical(c)
            r=c.r
            r.map="m"
            r.floors["m"]=(c.s.scene.floor,c.s.scene.trail)
            del r.plan
            m=c.m
            pending,predicted,adopted,finish=[threading.Event() for _ in range(4)]
            calls=[]
            def turn(*a):
                name=threading.current_thread().name
                calls.append(name)
                if name=="rua-next":
                    predicted.set()
                    return tool("p2")
                if pending.is_set():
                    return dict(stop="stop",calls=[],text="已停止",message=dict(role="assistant",content="已停止"))
                return tool("p1")
            m.turn=turn
            m.inspect=Mock(return_value={"发话方式":"当前请求","本轮要求":"其余任务","意图简述":"前台再出口","intent":"请狗移动"})
            def photo(*a,**kw):
                if not pending.is_set():
                    pending.set()
                    return NativeRobot.photo(r,*a,**kw)
                return picture()
            r.photo=photo
            def rpc(op,*a,**kw):
                assert op in ("watch","adopt")
                c.trace.append(op)
                if op=="adopt":adopted.set()
            r.call=rpc
            assert c.post("请带我去一下前台，再去出口")==200
            until(lambda:c.h.approval or not c.a.lock.locked())
            assert c.h.approval,(calls,c.messages("error"),c.messages("say"))
            assert c.h.approve(c.h.approval["id"],True,"task")
            wait(pending)
            time.sleep(.05)
            if mode=="reconnect":
                def session():
                    if r.up:return
                    r.heard=time.monotonic()
                    r.receive({"event":"ready"})
                    wait(finish)
                    r.closed.set()
                r.session=session
                worker=threading.Thread(target=r.serve,daemon=True)
                worker.start()
                until(lambda:not r.online)
                c.trace.append("offline")
                wait(adopted)
                assert r.online
                r.track(dict(x=2.,y=1.,yaw=0.))
            if mode=="stop":c.post("停")
            r.latest=dict(picture(),at=time.monotonic())
            join(c.a.thread)
            if mode=="reconnect":finish.set();join(worker)
            used=[e["applied"] for e in c.h.events.queue if e["type"]=="forecast"]
            print("pipeline",mode,"trace",c.trace,"forecast",used,"approvals",len(c.messages("approval")),
                  "model",calls,"say",c.messages("say"),"err",c.messages("error"))
            assert c.nav==[2] and "rua-next" not in calls and not used
            if mode=="reconnect":
                assert not c.h.task_ok and "adopt" in c.trace and not any(used)
            assert len(c.messages("approval"))==1

def double_stop():
    with Case() as c:
        active,finish=threading.Event(),threading.Event()
        def go(*args):
            active.set()
            wait(finish)
            c.r.check_halt()
        def action(key):
            c.trace.append(key)
            return dict(posture="sitting",settled=True)
        c.r.gesture=action
        c.move=go
        c.post("去前台")
        wait(active)
        out=[]
        t=threading.Thread(target=lambda:out.append(c.post("停下再坐下")))
        t.start()
        until(lambda:c.r.pause.called)
        assert c.post("停")==200
        finish.set()
        join(t)
        join(c.a.thread)
        print("double_stop",c.trace,out,"halt",c.r.halt.is_set(),"say",c.messages("say"))
        assert c.trace==["goto2","pause","pause"] and out==[409] and c.r.halt.is_set()

def approval():
    for policy in ("task", "each", "none"):
        for scope in ("once", "task"):
            with Case() as c:
                approval_for(c, policy, scope)


def approval_for(c, policy, scope):
    physical(c, policy)
    checks=[]
    def loop():
        for step in (1,2):
            c.h.confirm("确认导航","第%d步"%step)
            checks.append(step)
    t=threading.Thread(target=loop)
    t.start()
    until(lambda:c.h.approval)
    key = c.h.approval["id"]
    assert c.h.approve(key,True,scope)
    expected = 1 if policy==scope=="task" else 2
    if expected==2:
        until(lambda:c.h.approval and c.h.approval["id"]!=key)
        assert checks==[1] and c.h.approve(c.h.approval["id"],True,"once")
    join(t)
    print("confirmation",policy,scope,"approvals",len(c.messages("approval")),"passed",checks)
    assert checks==[1,2] and len(c.messages("approval"))==expected

def pipe():
    with Case() as c:
        physical(c)
        r=c.r
        del r.pause, r.call
        enter,release=threading.Event(),threading.Event()
        trace=[]
        def write(raw):
            req=json.loads(raw)
            if req["op"]=="ping":
                enter.set()
                wait(release)
            trace.append(req["op"])
            r.receive(dict(id=req["id"],ok=True,data={}))
        r.process=NS(stdin=NS(write=write,flush=lambda:None))
        ping=threading.Thread(target=lambda:r.call("ping"))
        ping.start()
        wait(enter)
        out=[]
        stop=threading.Thread(target=lambda:out.append(c.post()))
        stop.start()
        wait(r.halt)
        stop.join(.45)
        print("blocked_write","halt",r.halt.is_set(),"stop thread busy",stop.is_alive(),"delivered",list(trace))
        assert not stop.is_alive() and not trace and out==[503] and r.stop_failed
        assert "无法确认停稳，请用遥控器接管" in c.messages("error")
        release.set()
        join(ping); join(stop)
        until(lambda:len(trace)>=2)
        print("after_release",trace)
        assert trace==["ping","stop"]

def direct_brake():
    with Case() as c:
        physical(c)
        r = c.r
        del r.pause, r.call
        entered, release = threading.Event(), threading.Event()
        def write(raw):
            assert json.loads(raw)["op"] == "stop"
            entered.set()
            wait(release)
        r.process = NS(stdin=NS(write=write, flush=lambda: None))
        start = time.monotonic()
        try:
            assert c.post("停") == 503
            elapsed = time.monotonic() - start
            assert entered.is_set() and elapsed < .45 and r.stop_failed
            assert c.reply["error"] == "无法确认停稳，请用遥控器接管"
            print("stop write timeout", round(elapsed, 3), c.reply)
        finally:
            release.set()
        until(lambda: not r.urgent and not r.waiting)


def obstacle():
    from rua.robot import Reconsider
    for route in ("follow", "walk", "go_to"):
        with Case() as c:
            physical(c)
            c.h.begin()
            c.h.task_ok = True
            c.s.begin("去前台")
            if route == "follow":
                c.r.call = Mock(return_value=dict(reason="obstacle"))
                try:
                    c.r.follow([[2,1]])
                except Reconsider:
                    assert c.r.call.call_count == 1
                else:
                    raise AssertionError("建图停障仍会交回重试")
                continue
            if route == "walk":
                c.r.status["manual_enabled"] = True
                c.r.walk = Mock(return_value=dict(reason="obstacle"))
                result = c.h.invoke(c.s, "walk", dict(meters=.15))
                assert c.r.walk.call_count == 1
            else:
                c.r.goto = Mock(side_effect=Blocked("前方有障碍，已停下"))
                result = c.h.invoke(c.s, "go_to", dict(target="p1"))
                assert c.r.goto.call_count == 1
            assert not c.h.task_ok and result["stop_reason"] == "obstacle", result
            assert not c.h.invoke(c.s, "go_to", dict(target="p1"))["ok"]


def brake_protocol():
    from rua.native import driver
    with Case() as c:
        r=NativeRobot(c.t.config,fake=True)
        c.h.robot=c.s.robot=c.server.robot=r
        r.status.update(c.r.status)
        r.up=True
        r.heard=time.monotonic()
        r.refresh=lambda:r.status
        r.map="m"
        r.floors["m"]=(c.s.scene.floor,c.s.scene.trail)
        r.photo,r.settle=c.r.photo,c.r.settle
        r.track(dict(x=1.,y=1.,yaw=0.))
        c.r=r
        c.m.turn=Mock(return_value=tool("p1"))
        c.m.inspect=Mock(return_value={"intent":"请狗移动"})
        d=driver.Driver(Mock(fake=True),None,motion=True)
        flags=[]
        def reply(packet):
            flags.append(packet.get("narrow_stop"))
            r.receive(packet)
        d.out=NS(send=reply)
        def laser(**kw):
            # Simulate a consistent obstruction at the boundary of Driver.legs.
            err=driver.Blocked("窄处发现障碍，已停下",.38)
            err.narrow=True
            raise err
        def write(raw):
            req=json.loads(raw)
            c.trace.append(req["op"])
            d.reply(req,laser)
        r.process=NS(stdin=NS(write=write,flush=lambda:None))
        c.task("去前台")
        print("brake_protocol",c.trace,"narrow_stop",flags,"model",c.m.turn.call_count)
        assert c.trace==["navigate"] and flags==[True] and not c.m.turn.called
if __name__=="__main__":
    cases = [stop_plan, stop_queue, double_stop, narrow, real_retry, approval, pipeline,
             pipe, direct_brake, forecast, real, brake_protocol, obstacle]
    for case in cases:
        if len(sys.argv)==1 or case.__name__ in sys.argv[1:]:
            case()
            print("PASS",case.__name__)
