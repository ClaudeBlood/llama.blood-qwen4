"""Chat sheets with tools, thinking and tool results, from the official template."""
import json,sys,datetime
from jinja2.sandbox import ImmutableSandboxedEnvironment
env=ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True,extensions=['jinja2.ext.loopcontrols'])
def exc(m): raise ValueError(m)
env.globals['raise_exception']=exc; env.globals['strftime_now']=lambda f:datetime.datetime(2026,12,27).strftime(f)
env.filters['tojson']=lambda v,sort_keys=False,separators=None,indent=None,ensure_ascii=False:json.dumps(v,sort_keys=sort_keys,separators=tuple(separators) if separators else None,indent=indent,ensure_ascii=ensure_ascii)
t=env.from_string(open('ref/chat_template.jinja').read().replace('{%- generation -%}','').replace('{%- endgeneration -%}',''))
F=lambda n,d,p:{'type':'function','function':{'name':n,'description':d,'parameters':p}}
RD=F('read_file','Read a file',{'type':'object','properties':{'path':{'type':'string'}},'required':['path']})
WR=F('write_file','Write a "file" <fully>',{'type':'object','properties':{'path':{'type':'string'},'content':{'type':'string','description':'é & ü'}},'required':['path','content']})
LS=F('list_files','List files',{'type':'object','properties':{}})
U={'role':'user','content':'Fix lib.rs so the tests pass.'}; S={'role':'system','content':'You are a coding agent.'}
call=lambda i,n,a:{'id':i,'type':'function','function':{'name':n,'arguments':a}}
A1={'role':'assistant','content':'','reasoning_content':'I should look first.','tool_calls':[call('c1','list_files',{})]}
R1={'role':'tool','tool_call_id':'c1','content':'lib.rs\ntest.rs'}
A2={'role':'assistant','content':'Reading both.','tool_calls':[call('c2','read_file',{'path':'lib.rs'}),call('c3','read_file',{'path':'test.rs'})]}
R2=[{'role':'tool','tool_call_id':'c2','content':'fn a() { "x\\n" }'},{'role':'tool','tool_call_id':'c3','content':''}]
A3={'role':'assistant','content':'Done.','reasoning_content':'All good.'}
cases={'tools_first':([S,U],[LS,RD,WR]),'tools_no_system':([U],[RD]),'one_call':([S,U,A1,R1],[LS,RD,WR]),'two_calls':([S,U,A1,R1,A2]+R2,[LS,RD,WR]),'finished_next':([S,U,A1,R1,A3,{'role':'user','content':'Thanks. Now add a test.'}],[LS,RD,WR]),'think_no_tools':([U,A3,{'role':'user','content':'Why?'}],None),
 'write_args':([U,{'role':'assistant','content':'','tool_calls':[call('w','write_file',{'path':'a.rs','content':'let s = "<|end_message|>";\n\t// é'})]},{'role':'tool','tool_call_id':'w','content':'written'}],[WR])}
out=[]
for n,(m,tl) in cases.items():
    for e in ('none','low','medium','high'):
        try: r=t.render(messages=m,tools=tl,add_generation_prompt=True,reasoning_effort=e)
        except Exception as x: r=None; print(n,e,'ERR',x)
        out.append(dict(name=n,effort=e,messages=m,tools=tl,text=r))
json.dump(out,open('vec/chat_tools.json','w'),ensure_ascii=False,indent=1); print(len(out)); print(out[5]['text']); print('-----'); print(out[13]['text'][-900:])
