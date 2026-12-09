import { useEffect, useState } from 'react'
import type { FormEvent, ReactNode } from 'react'
import { BrowserRouter, Link, NavLink, Navigate, Route, Routes, useNavigate } from 'react-router-dom'
import { LayoutDashboard, ScanLine, MessageSquareText, FlaskConical, Sprout, CloudSun, History, FileText, UserRound, Settings as SettingsIcon, Menu, X, Leaf, ShieldCheck, UploadCloud, Send, Bell, Eye, EyeOff, Search, LogOut, ChevronDown, Thermometer, Droplets, Wind, AlertTriangle, Tractor } from 'lucide-react'
import { AnimatePresence, motion } from 'framer-motion'
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts'
import axios from 'axios'

const api = axios.create({ baseURL: import.meta.env.VITE_API_BASE_URL || '/api' })
api.interceptors.request.use((config) => {
  const token = localStorage.getItem('agriwise_token')
  if (token) config.headers.Authorization = `Bearer ${token}`
  return config
})
let refreshInProgress: Promise<string | null> | null = null
api.interceptors.response.use(
  response=>response,
  async error=>{
    const original=error.config
    if(error.response?.status===401&&!original?._retry&&original?.url!=='/auth/refresh'){
      original._retry=true
      const refreshToken=localStorage.getItem('agriwise_refresh_token')
      if(refreshToken){
        refreshInProgress ??= api.post('/auth/refresh',{refresh_token:refreshToken}).then(({data})=>{
          localStorage.setItem('agriwise_token',data.access_token)
          localStorage.setItem('agriwise_refresh_token',data.refresh_token)
          return data.access_token as string
        }).catch(()=>{
          localStorage.removeItem('agriwise_token')
          localStorage.removeItem('agriwise_refresh_token')
          localStorage.removeItem('agriwise_user')
          return null
        }).finally(()=>{refreshInProgress=null})
        const accessToken=await refreshInProgress
        if(accessToken){
          original.headers.Authorization=`Bearer ${accessToken}`
          return api(original)
        }
      }
    }
    return Promise.reject(error)
  }
)

async function downloadPdf(path: string) {
  const response = await api.get<Blob>(path, { responseType: 'blob' })
  const disposition = response.headers['content-disposition']
  const filename = typeof disposition === 'string'
    ? disposition.match(/filename="?([^";]+)"?/)?.[1]
    : undefined
  const url = URL.createObjectURL(response.data)
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = filename || 'agriwise-report.pdf'
  document.body.appendChild(anchor)
  anchor.click()
  anchor.remove()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}

function ReportDownloadButton({ path, label, className }: { path: string; label: string; className: string }) {
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const download = async () => {
    setLoading(true)
    setError('')
    try {
      await downloadPdf(path)
    } catch {
      setError('Unable to download the PDF report. Please try again.')
    } finally {
      setLoading(false)
    }
  }

  return <div>
    <button type="button" disabled={loading} onClick={download} className={`${className} disabled:opacity-60`}>
      {loading ? 'Preparing PDF...' : label}
    </button>
    {error && <p role="alert" className="mt-2 text-xs text-red-700">{error}</p>}
  </div>
}

const languages = [['en','English'],['kn','ಕನ್ನಡ'],['hi','हिन्दी'],['te','తెలుగు'],['ta','தமிழ்'],['ml','മലയാളം'],['mr','मराठी'],['bn','বাংলা'],['gu','ગુજરાતી'],['pa','ਪੰਜਾਬੀ'],['or','ଓଡ଼ିଆ'],['as','অসমীয়া']]


function AuthModal({ mode, close }: { mode:'login'|'register'; close:()=>void }) {
  const navigate = useNavigate()
  const [busy,setBusy] = useState(false); const [error,setError] = useState('')
  const submit = async (event:FormEvent<HTMLFormElement>) => {
    event.preventDefault(); setBusy(true); setError('')
    const form = new FormData(event.currentTarget)
    const payload = { name:String(form.get('name')||''), email:String(form.get('email')), password:String(form.get('password')), preferred_language:'en' }
    try {
      const endpoint = mode === 'register' ? '/auth/register' : '/auth/login'
      const body = mode === 'login' ? {email:payload.email,password:payload.password} : payload
      const {data} = await api.post(endpoint, body)
      localStorage.setItem('agriwise_token',data.access_token); localStorage.setItem('agriwise_refresh_token',data.refresh_token); localStorage.setItem('agriwise_user',JSON.stringify(data.user))
      close(); navigate('/dashboard')
    } catch(e:any) { setError(e.response?.data?.detail || 'Unable to complete the request') } finally { setBusy(false) }
  }
  return <div className="fixed inset-0 z-50 grid place-items-center bg-ink/45 p-4 backdrop-blur-sm" onMouseDown={close}>
    <div className="w-full max-w-md rounded-3xl bg-white p-7 text-[#18332A] shadow-2xl" onMouseDown={e=>e.stopPropagation()}>
      <div className="mb-6 flex items-center justify-between"><div><p className="text-sm font-bold text-leaf">AGRIWISE AI</p><h2 className="mt-1 text-2xl font-bold">{mode==='login'?'Welcome back':'Create your account'}</h2></div><button aria-label="Close" onClick={close} className="rounded-full p-2 hover:bg-slate-100"><X size={20}/></button></div>
      <form onSubmit={submit} className="space-y-4">
        {mode==='register'&&<label className="block text-sm font-semibold">Full name<input name="name" required minLength={2} className="mt-2 w-full rounded-xl border border-slate-200 bg-white px-4 py-3 text-[#18332A] outline-none focus:border-leaf"/></label>}
        <label className="block text-sm font-semibold">Email<input name="email" type="email" required className="mt-2 w-full rounded-xl border border-slate-200 bg-white px-4 py-3 text-[#18332A] outline-none focus:border-leaf"/></label>
        <label className="block text-sm font-semibold">Password<input name="password" type="password" required minLength={8} className="mt-2 w-full rounded-xl border border-slate-200 bg-white px-4 py-3 text-[#18332A] outline-none focus:border-leaf"/></label>
        {error&&<p className="rounded-lg bg-red-50 px-3 py-2 text-sm text-red-700">{error}</p>}
        <button disabled={busy} className="w-full rounded-xl bg-forest py-3 font-bold text-white hover:bg-leaf disabled:opacity-60">{busy?'Please wait...':mode==='login'?'Sign in':'Create account'}</button>
      </form>
    </div>
  </div>
}

const authBackground = 'https://images.unsplash.com/photo-1500382017468-9049fed747ef?auto=format&fit=crop&w=2200&q=88'

function ForgotPassword() {
  const [busy,setBusy]=useState(false)
  const [message,setMessage]=useState('')
  const [resetToken,setResetToken]=useState('')
  const [resetRequested,setResetRequested]=useState(false)
  const [newPassword,setNewPassword]=useState('')
  const [confirmPassword,setConfirmPassword]=useState('')
  const requestReset=async(event:FormEvent<HTMLFormElement>)=>{
    event.preventDefault()
    const form=new FormData(event.currentTarget)
    setBusy(true);setMessage('')
    try{
      const r=await api.post('/auth/password-reset/request',{email:String(form.get('email'))})
      setResetToken(r.data.reset_token||'')
      setResetRequested(true)
      setMessage('If the account exists, reset instructions have been prepared.')
    }catch(e:any){setMessage(e.response?.data?.detail||'Unable to prepare password reset')}
    finally{setBusy(false)}
  }
  const confirmReset=async(event:FormEvent<HTMLFormElement>)=>{
    event.preventDefault()
    if(newPassword!==confirmPassword){setMessage('Passwords do not match');return}
    setBusy(true)
    try{
      await api.post('/auth/password-reset/confirm',{token:resetToken,new_password:newPassword})
      setMessage('Password reset successfully. You can now sign in.')
      setResetToken('')
      setResetRequested(false)
    }catch(e:any){setMessage(e.response?.data?.detail||'Unable to reset password')}
    finally{setBusy(false)}
  }
  return <main className="relative grid min-h-[100svh] place-items-center overflow-hidden px-4 py-8 text-white">
    <motion.img initial={{scale:1.05}} animate={{scale:1}} src={authBackground} alt="" className="absolute inset-0 h-full w-full object-cover"/>
    <div className="absolute inset-0 bg-[linear-gradient(135deg,rgba(4,24,17,.92),rgba(9,70,52,.55),rgba(3,17,12,.88))]"/>
    <section className="relative z-10 w-full max-w-md rounded-[28px] border border-[#B6E34A]/20 bg-[#092D22]/85 p-7 backdrop-blur-xl">
      <Link to="/" className="flex items-center justify-center gap-3"><Leaf size={20}/><span className="text-sm font-bold tracking-[.18em]">AGRIWISE AI</span></Link>
      <h1 className="mt-7 text-center text-2xl font-bold">Reset password</h1>
      <form onSubmit={requestReset} className="mt-6 space-y-4"><label className="block text-sm font-semibold">Email address<input name="email" type="email" required className="mt-2 w-full rounded-xl border border-white/10 bg-black/20 px-4 py-3 outline-none"/></label><button disabled={busy} className="w-full rounded-xl bg-[#B6E34A] py-3 font-bold text-[#092D22] disabled:opacity-50">Request reset</button></form>
      {resetRequested&&<form onSubmit={confirmReset} className="mt-5 space-y-3"><label className="block text-sm font-semibold">Reset token<input value={resetToken} onChange={event=>setResetToken(event.target.value)} required minLength={20} autoComplete="one-time-code" placeholder="Paste the token from your email" className="mt-2 w-full rounded-xl border border-white/10 bg-black/20 px-4 py-3 outline-none"/></label><input value={newPassword} onChange={event=>setNewPassword(event.target.value)} type="password" required minLength={8} autoComplete="new-password" placeholder="New password" className="w-full rounded-xl border border-white/10 bg-black/20 px-4 py-3 outline-none"/><input value={confirmPassword} onChange={event=>setConfirmPassword(event.target.value)} type="password" required minLength={8} autoComplete="new-password" placeholder="Confirm password" className="w-full rounded-xl border border-white/10 bg-black/20 px-4 py-3 outline-none"/><button disabled={busy} className="w-full rounded-xl border border-[#B6E34A]/40 py-3 font-bold text-[#CBEA70]">Confirm reset</button></form>}
      {message&&<p role="status" className="mt-4 rounded-xl bg-white/10 p-3 text-sm">{message}</p>}
      <Link to="/login" className="mt-5 block text-center text-sm font-bold text-[#B6E34A]">Back to sign in</Link>
    </section>
  </main>
}

function AuthPage({ register=false }: { register?: boolean }) {
  const navigate=useNavigate()
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState('')
  const [success,setSuccess]=useState('')
  const [showPassword,setShowPassword]=useState(false)
  const [showConfirm,setShowConfirm]=useState(false)

  const submit=async(event:FormEvent<HTMLFormElement>)=>{
    event.preventDefault()
    setBusy(true);setError('');setSuccess('')
    const form=new FormData(event.currentTarget)
    const email=String(form.get('email'))
    const password=String(form.get('password'))
    if(register){
      const confirm=String(form.get('confirm'))
      if(password!==confirm){setError('Passwords do not match');setBusy(false);return}
      const phone=String(form.get('phone')||'').trim()
      if(phone.length<7){setError('Enter a valid phone number');setBusy(false);return}
      const payload={
        name:String(form.get('name')),
        email,
        phone,
        password,
        preferred_language:String(form.get('language')||'en'),
      }
      try{
        const {data}=await api.post('/auth/register',payload)
        localStorage.setItem('agriwise_token',data.access_token)
        localStorage.setItem('agriwise_refresh_token',data.refresh_token)
        localStorage.setItem('agriwise_user',JSON.stringify(data.user))
        setSuccess('Account created successfully.')
        window.setTimeout(()=>navigate('/dashboard'),450)
      }catch(e:any){
        setError(e.response?.data?.detail || 'Registration failed. Please check your information.')
      }finally{setBusy(false)}
      return
    }
    try{
      const {data}=await api.post('/auth/login',{email,password})
      localStorage.setItem('agriwise_token',data.access_token)
      localStorage.setItem('agriwise_refresh_token',data.refresh_token)
      localStorage.setItem('agriwise_user',JSON.stringify(data.user))
      setSuccess('Signed in successfully.')
      window.setTimeout(()=>navigate('/dashboard'),350)
    }catch(e:any){
      setError(e.response?.data?.detail || 'Invalid email or password.')
    }finally{setBusy(false)}
  }

  return <main className="relative grid min-h-[100svh] place-items-center overflow-hidden px-4 py-8 text-white">
    <motion.img initial={{scale:1.08}} animate={{scale:1}} transition={{duration:12,ease:'easeOut'}} src={authBackground} alt="" className="absolute inset-0 h-full w-full object-cover"/>
    <div className="absolute inset-0 bg-[linear-gradient(135deg,rgba(4,24,17,.92),rgba(9,70,52,.55),rgba(3,17,12,.88))]"/>
    <motion.section initial={{opacity:0,y:24}} animate={{opacity:1,y:0}} transition={{duration:.65,ease:'easeOut'}} className={`relative z-10 w-full ${register?'max-w-xl':'max-w-md'} rounded-[28px] border border-[#B6E34A]/20 bg-[#092D22]/80 p-6 shadow-[0_24px_80px_rgba(0,0,0,.38)] backdrop-blur-xl md:p-8`}>
      <Link to="/" className="flex items-center justify-center gap-3"><span className="grid h-11 w-11 place-items-center rounded-full border border-white/35"><Leaf size={21}/></span><span className="text-sm font-bold tracking-[.18em]">AGRIWISE <span className="text-[#B6E34A]">AI</span></span></Link>
      <div className="mt-7 text-center"><h1 className="text-3xl font-bold">{register?'Create Your Account':'Welcome Back'}</h1><p className="mt-2 text-sm text-[#C9D8CE]">{register?'Join your intelligent farming companion.':'Your intelligent farming companion.'}</p></div>
      <form onSubmit={submit} className="mt-7 space-y-4">
        {register&&<label className="block text-xs font-bold uppercase tracking-[.12em] text-[#C9D8CE]">Full name<input name="name" required minLength={2} className="mt-2 w-full rounded-xl border border-white/10 bg-black/20 px-4 py-3.5 text-sm text-white outline-none transition placeholder:text-white/35 focus:border-[#B6E34A]/70" placeholder="Enter full name"/></label>}
        <label className="block text-xs font-bold uppercase tracking-[.12em] text-[#C9D8CE]">Email address<input name="email" type="email" required className="mt-2 w-full rounded-xl border border-white/10 bg-black/20 px-4 py-3.5 text-sm text-white outline-none transition placeholder:text-white/35 focus:border-[#B6E34A]/70" placeholder="farmer@example.com"/></label>
        {register&&<label className="block text-xs font-bold uppercase tracking-[.12em] text-[#C9D8CE]">Phone number<input name="phone" type="tel" required className="mt-2 w-full rounded-xl border border-white/10 bg-black/20 px-4 py-3.5 text-sm text-white outline-none transition placeholder:text-white/35 focus:border-[#B6E34A]/70" placeholder="+91 98765 43210"/></label>}
        <label className="block text-xs font-bold uppercase tracking-[.12em] text-[#C9D8CE]">Password<div className="mt-2 flex items-center rounded-xl border border-white/10 bg-black/20 focus-within:border-[#B6E34A]/70"><input name="password" type={showPassword?'text':'password'} required minLength={8} className="min-w-0 flex-1 bg-transparent px-4 py-3.5 text-sm text-white outline-none placeholder:text-white/35" placeholder="Minimum 8 characters"/><button type="button" aria-label={showPassword?'Hide password':'Show password'} onClick={()=>setShowPassword(value=>!value)} className="px-4 text-[#C9D8CE]">{showPassword?<EyeOff size={18}/>:<Eye size={18}/>}</button></div></label>
        {register&&<label className="block text-xs font-bold uppercase tracking-[.12em] text-[#C9D8CE]">Confirm password<div className="mt-2 flex items-center rounded-xl border border-white/10 bg-black/20 focus-within:border-[#B6E34A]/70"><input name="confirm" type={showConfirm?'text':'password'} required minLength={8} className="min-w-0 flex-1 bg-transparent px-4 py-3.5 text-sm text-white outline-none" placeholder="Repeat password"/><button type="button" aria-label={showConfirm?'Hide confirmation':'Show confirmation'} onClick={()=>setShowConfirm(value=>!value)} className="px-4 text-[#C9D8CE]">{showConfirm?<EyeOff size={18}/>:<Eye size={18}/>}</button></div></label>}
        {register&&<label className="block text-xs font-bold uppercase tracking-[.12em] text-[#C9D8CE]">Preferred language<select name="language" className="mt-2 w-full rounded-xl border border-white/10 bg-[#092D22] px-4 py-3.5 text-sm text-white outline-none focus:border-[#B6E34A]/70">{languages.map(([value,label])=><option key={value} value={value}>{label}</option>)}</select></label>}
        {!register&&<div className="flex items-center justify-between text-sm"><label className="flex items-center gap-2 text-[#C9D8CE]"><input type="checkbox" name="remember" className="accent-[#B6E34A]"/>Remember me</label><Link to="/forgot-password" className="text-[#B6E34A]">Forgot password?</Link></div>}
        {error&&<motion.p initial={{opacity:0}} animate={{opacity:1}} className="rounded-xl border border-red-300/20 bg-red-950/35 px-4 py-3 text-sm text-red-100">{error}</motion.p>}
        {success&&<motion.p initial={{opacity:0}} animate={{opacity:1}} className="rounded-xl border border-[#B6E34A]/20 bg-[#B6E34A]/10 px-4 py-3 text-sm text-[#DDF3A7]">{success}</motion.p>}
        <button disabled={busy} className="w-full rounded-xl bg-[#B6E34A] py-4 text-sm font-bold uppercase tracking-[.12em] text-[#092D22] shadow-[0_10px_30px_rgba(182,227,74,.16)] transition hover:bg-[#CBEA70] disabled:opacity-60">{busy?(register?'Creating account...':'Signing in...'):(register?'Create Account':'Sign In')}</button>
      </form>
      <p className="mt-6 text-center text-sm text-[#C9D8CE]">{register?'Already have an account?':'Don\'t have an account?'} <Link to={register?'/login':'/register'} className="font-bold text-[#B6E34A]">{register?'Sign In':'Create Account'}</Link></p>
    </motion.section>
  </main>
}

function Landing() {
  const [auth,setAuth] = useState<'login'|'register'|null>(null)
  const [slide,setSlide] = useState(0)
  const [paused,setPaused] = useState(false)
  const [menuOpen,setMenuOpen] = useState(false)
  const slides = [
    {eyebrow:'INTELLIGENT CROP CARE',title:'KNOW YOUR CROPS.',accent:'GROW WITH CONFIDENCE.',description:'AI-powered leaf analysis turns every field observation into clear, timely farm guidance.',image:'https://images.unsplash.com/photo-1500937386664-56d1dfef3854?auto=format&fit=crop&w=2200&q=88'},
    {eyebrow:'RICE FIELD INTELLIGENCE',title:'PROTECT EVERY HARVEST.',accent:'FROM THE FIRST SYMPTOM.',description:'Identify crop disease risks, understand symptoms and receive practical next steps.',image:'https://images.unsplash.com/photo-1534263431674-1b2a5ad0c4a8?auto=format&fit=crop&w=2200&q=88'},
    {eyebrow:'SOIL. WEATHER. CROPS.',title:'BETTER DECISIONS.',accent:'START BELOW THE SURFACE.',description:'Combine soil health and local conditions with intelligent crop recommendations.',image:'https://images.unsplash.com/photo-1471193945509-9ad0617afabf?auto=format&fit=crop&w=2200&q=88'},
    {eyebrow:'AGRICULTURE WITH INSIGHT',title:'THE FUTURE OF FARMING.',accent:'IS READY WHEN YOU ARE.',description:'An accessible farming assistant built for Indian crops, climates and languages.',image:'https://images.unsplash.com/photo-1625246333195-78d9c38ad449?auto=format&fit=crop&w=2200&q=88'},
  ]
  useEffect(()=>{
    if(paused)return
    const timer=window.setInterval(()=>setSlide(value=>(value+1)%slides.length),6500)
    return ()=>window.clearInterval(timer)
  },[paused,slides.length])

  const go=(direction:number)=>setSlide(value=>(value+direction+slides.length)%slides.length)
  const current=slides[slide]
  return <div className="min-h-screen bg-[#07140f] text-white">
    {auth&&<AuthModal mode={auth} close={()=>setAuth(null)}/>}
    <main className="relative min-h-[100svh] overflow-hidden" onMouseEnter={()=>setPaused(true)} onMouseLeave={()=>setPaused(false)}>
      <AnimatePresence mode="wait">
        <motion.div key={slide} initial={{opacity:0}} animate={{opacity:1}} exit={{opacity:0}} transition={{duration:.9}} className="absolute inset-0">
          <motion.img key={`image-${slide}`} src={current.image} alt="Agricultural field" initial={{scale:1.08,x:12}} animate={{scale:1.02,x:0}} transition={{duration:7.2,ease:'easeOut'}} className="h-full w-full object-cover"/>
        </motion.div>
      </AnimatePresence>
      <div className="absolute inset-0 bg-[linear-gradient(90deg,rgba(3,18,12,.82)_0%,rgba(5,20,13,.58)_48%,rgba(4,18,12,.25)_100%)]"/>
      <div className="absolute inset-0 bg-[linear-gradient(180deg,rgba(2,12,8,.62)_0%,transparent_25%,transparent_65%,rgba(2,12,8,.72)_100%)]"/>

      <nav className="absolute inset-x-0 top-0 z-30 border-b border-white/10">
        <div className="mx-auto flex h-20 max-w-[1450px] items-center justify-between px-5 md:px-10">
          <Link to="/" className="flex items-center gap-3">
            <span className="grid h-10 w-10 place-items-center rounded-full border border-white/50"><Leaf size={20}/></span>
            <span className="text-sm font-bold tracking-[.16em]">AGRIWISE <span className="text-[#A6C96C]">AI</span></span>
          </Link>
          <div className="hidden items-center gap-7 text-[12px] font-semibold uppercase tracking-[.14em] lg:flex">
            <Link className="text-[#B9D58A]" to="/">Home</Link>
            <Link className="transition hover:text-[#B9D58A]" to="/detect">Crop Disease Detection</Link>
            <Link className="transition hover:text-[#B9D58A]" to="/crops">Crop Recommendation</Link>
            <Link className="transition hover:text-[#B9D58A]" to="/assistant">AI Assistant</Link>
            <a className="transition hover:text-[#B9D58A]" href="#about">About</a>
            <button onClick={()=>setAuth('login')} className="border-l border-white/25 pl-7 text-white">Login</button>
          </div>
          <button aria-label="Open navigation" onClick={()=>setMenuOpen(value=>!value)} className="grid h-11 w-11 place-items-center rounded-full border border-white/30 lg:hidden"><Menu size={20}/></button>
        </div>
        {menuOpen&&<div className="mx-4 rounded-sm border border-white/10 bg-[#07140f]/95 p-5 lg:hidden">{[['Home','/'],['Crop Disease Detection','/detect'],['Crop Recommendation','/crops'],['AI Assistant','/assistant']].map(([label,path])=><Link key={path} to={path} onClick={()=>setMenuOpen(false)} className="block border-b border-white/10 py-3 text-sm font-semibold uppercase tracking-wider">{label}</Link>)}<button onClick={()=>{setMenuOpen(false);setAuth('login')}} className="pt-4 text-sm font-semibold uppercase tracking-wider">Login</button></div>}
      </nav>

      <div className="relative z-10 flex min-h-[100svh] items-center justify-center px-5 pb-24 pt-28 text-center">
        <AnimatePresence mode="wait">
          <motion.div key={`copy-${slide}`} initial={{opacity:0,y:24}} animate={{opacity:1,y:0}} exit={{opacity:0,y:-18}} transition={{duration:.7,delay:.12}} className="max-w-[980px]">
            <p className="mb-5 text-[10px] font-bold tracking-[.38em] text-[#B9D58A] md:text-xs">{current.eyebrow}</p>
            <h1 className="text-[clamp(2.6rem,7vw,6.8rem)] font-black leading-[.92] tracking-[.01em]">
              <span className="block">{current.title}</span>
              <span className="mt-3 block text-[.72em] font-light tracking-[.06em] text-white/90">{current.accent}</span>
            </h1>
            <p className="mx-auto mt-7 max-w-[590px] text-sm leading-7 text-white/78 md:text-base">{current.description}</p>
            <div className="mt-8 flex flex-wrap items-center justify-center gap-3">
              {slide===0?<><a href="#about" className="min-w-44 border border-white/50 px-6 py-3.5 text-[11px] font-bold uppercase tracking-[.18em] transition hover:bg-white hover:text-[#07140f]">Explore AGRIWISE AI</a><Link to="/detect" className="min-w-44 bg-[#A6C96C] px-6 py-3.5 text-[11px] font-bold uppercase tracking-[.18em] text-[#07140f] transition hover:bg-white">Detect Crop Disease</Link></>:<Link to={slide===2?'/crops':slide===3?'/assistant':'/detect'} className="min-w-44 border border-white/50 px-6 py-3.5 text-[11px] font-bold uppercase tracking-[.18em] transition hover:bg-white hover:text-[#07140f]">{slide===3?'Talk to AI Assistant':'Explore This Solution'}</Link>}
            </div>
          </motion.div>
        </AnimatePresence>
      </div>

      <svg aria-hidden="true" className="absolute right-0 top-[18%] z-[11] hidden h-[58%] w-[24%] text-[#C2D98F]/70 md:block" viewBox="0 0 280 620" fill="none">
        <path d="M96 620V500M96 500c70-38 106-99 106-175M202 325c-64-20-106-76-106-132M96 193c59-22 95-68 95-123M191 70c-52-3-95-21-95-70" stroke="currentColor" strokeWidth="1.4"/>
        <path d="M96 500l46-44m-46 10l-42-42m98 76l-42-44m-14-313l-42-42m42 42l42-42m42 157l-42-42m42 42l42-42M202 325l42-42M96 193l42-42M96 193l-42-42M191 70l42-42M191 70l-42-42" stroke="currentColor" strokeWidth="1"/>
        <path d="M142 456l-9 22 9 20 9-20-9-22zm60-131l-9 22 9 20 9-20-9-22zm-164 89l9 22-9 20-9-20 9-22zm75-241l-9 22 9 20 9-20-9-22zm88-123l-9 22 9 20 9-20-9-22z" stroke="currentColor" strokeWidth="1"/>
      </svg>

      <div className="absolute bottom-7 left-1/2 z-20 flex -translate-x-1/2 items-center gap-3 md:bottom-10">
        <button aria-label="Previous slide" onClick={()=>go(-1)} className="grid h-10 w-10 place-items-center rounded-full border border-white/35 text-white/80 transition hover:bg-white hover:text-[#07140f]">‹</button>
        <div className="flex items-center gap-2">{slides.map((_,index)=><button aria-label={`Go to slide ${index+1}`} key={index} onClick={()=>setSlide(index)} className={`h-1 transition-all ${slide===index?'w-10 bg-[#B9D58A]':'w-5 bg-white/45'}`}/>)}</div>
        <button aria-label="Next slide" onClick={()=>go(1)} className="grid h-10 w-10 place-items-center rounded-full border border-white/35 text-white/80 transition hover:bg-white hover:text-[#07140f]">›</button>
      </div>
      <div className="absolute bottom-9 right-8 z-20 hidden text-[10px] font-bold tracking-[.24em] text-white/60 md:block">0{slide+1} / 0{slides.length}</div>
    </main>

    <section id="about" className="bg-[#F4F1E7] px-5 py-20 text-[#173126] md:px-10">
      <div className="mx-auto grid max-w-[1450px] gap-10 md:grid-cols-[.7fr_1.3fr]">
        <p className="text-xs font-bold uppercase tracking-[.28em] text-[#66804A]">Agricultural intelligence</p>
        <div><h2 className="max-w-4xl text-4xl font-light leading-tight md:text-6xl">One platform for healthier crops and informed decisions.</h2><div className="mt-8 flex flex-wrap gap-3"><Link to="/detect" className="border border-[#173126] px-5 py-3 text-xs font-bold uppercase tracking-wider">Disease detection</Link><Link to="/crops" className="border border-[#173126] px-5 py-3 text-xs font-bold uppercase tracking-wider">Crop recommendation</Link><Link to="/assistant" className="border border-[#173126] px-5 py-3 text-xs font-bold uppercase tracking-wider">Talk to assistant</Link></div></div>
      </div>
    </section>
  </div>
}

const menuItems = [
  ['/dashboard', LayoutDashboard, 'Overview'], ['/detect', ScanLine, 'Disease Detection'],
  ['/assistant', MessageSquareText, 'AI Farming Assistant'], ['/soil', FlaskConical, 'Soil Analysis'],
  ['/crops', Sprout, 'Crop Recommendation'], ['/weather', CloudSun, 'Weather Advisory'],
  ['/history', History, 'Detection History'],   ['/reports', FileText, 'Reports'],
  ['/profile', UserRound, 'Profile'], ['/settings', SettingsIcon, 'Settings'],
]

function Protected({ children }: { children: ReactNode }) {
  return localStorage.getItem('agriwise_token') ? children : <Navigate to="/login" replace />
}

function DashboardLayout({ children, title }: { children: ReactNode; title: string }) {
  const [open,setOpen] = useState(false)
  const [searchTerm,setSearchTerm] = useState('')
  const [notificationCount,setNotificationCount] = useState(0)
  const [notificationsOpen,setNotificationsOpen] = useState(false)
  const [notificationRows,setNotificationRows] = useState<any[]>([])
  const navigate=useNavigate()
  const user = JSON.parse(localStorage.getItem('agriwise_user') || '{}')
  useEffect(()=>{
    const load=()=>api.get('/notifications').then(r=>{
      setNotificationCount(r.data.unread_count||0)
      setNotificationRows(r.data.notifications||[])
    }).catch(()=>{})
    load()
    const timer=window.setInterval(load,60000)
    return ()=>window.clearInterval(timer)
  },[])
  const logout=()=>{
    api.post('/auth/logout').catch(()=>{})
    localStorage.removeItem('agriwise_token')
    localStorage.removeItem('agriwise_refresh_token')
    localStorage.removeItem('agriwise_user')
    navigate('/login')
  }
  const submitSearch=(event:FormEvent)=>{
    event.preventDefault()
    const query=searchTerm.trim().toLowerCase()
    if(!query)return
    if(query.includes('weather')||query.includes('rain')) navigate('/weather')
    else if(query.includes('soil')||query.includes('fertil')) navigate('/soil')
    else if(query.includes('crop')||query.includes('recommend')) navigate('/crops')
    else if(query.includes('report')||query.includes('history')) navigate('/history')
    else if(query.includes('profile')||query.includes('setting')) navigate('/profile')
    else navigate('/assistant')
  }
  return <div className="relative min-h-screen overflow-x-hidden bg-[#061811] text-[#F5F8F3]">
    <div className="fixed inset-0 bg-[url('https://images.unsplash.com/photo-1500382017468-9049fed747ef?auto=format&fit=crop&w=2200&q=70')] bg-cover bg-center"/>
    <div className="fixed inset-0 bg-[linear-gradient(135deg,rgba(5,24,17,.97),rgba(9,70,52,.82),rgba(3,17,12,.94))]"/>
    <aside className={`fixed inset-y-0 left-0 z-50 flex w-[238px] flex-col overflow-hidden border-r border-white/10 bg-[#092D22]/92 backdrop-blur-xl transition lg:translate-x-0 ${open?'translate-x-0':'-translate-x-full'}`}>
      <div className="flex h-[74px] shrink-0 items-center justify-between border-b border-white/10 px-5">
        <Link to="/dashboard" className="flex items-center gap-3"><span className="grid h-9 w-9 place-items-center rounded-full border border-[#B6E34A]/40"><Leaf size={18}/></span><span className="text-xs font-bold tracking-[.12em]">AGRIWISE <span className="text-[#B6E34A]">AI</span></span></Link>
        <button className="lg:hidden" onClick={()=>setOpen(false)}><X size={20}/></button>
      </div>
      <nav className="min-h-0 flex-1 overflow-y-auto overscroll-contain px-3 py-4">{menuItems.map(([path,Icon,label]:any)=><NavLink key={path} to={path} onClick={()=>setOpen(false)} className={({isActive})=>`mb-1 flex items-center gap-3 rounded-xl px-3 py-2.5 text-sm transition ${isActive?'bg-[#B6E34A]/15 text-[#CBEA70]':'text-white/65 hover:bg-white/5 hover:text-white'}`}><Icon size={17}/>{label}</NavLink>)}{user.role==='admin'&&<NavLink to="/admin" onClick={()=>setOpen(false)} className={({isActive})=>`mb-1 flex items-center gap-3 rounded-xl px-3 py-2.5 text-sm transition ${isActive?'bg-[#B6E34A]/15 text-[#CBEA70]':'text-white/65 hover:bg-white/5 hover:text-white'}`}><ShieldCheck size={17}/>Admin Analytics</NavLink>}</nav>
      <div className="mt-auto shrink-0 px-3 pb-5">
        <Link to="/assistant" className="block rounded-2xl border border-[#B6E34A]/15 bg-[#B6E34A]/10 p-4"><div className="flex items-center gap-2 text-xs font-bold text-[#CBEA70]"><MessageSquareText size={16}/>AI ASSISTANT</div><p className="mt-2 text-[11px] leading-5 text-white/55">Ask about crops, soil and farming.</p></Link>
        <button onClick={logout} className="mt-3 flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-sm text-white/60 hover:bg-white/5 hover:text-white"><LogOut size={17}/>Logout</button>
      </div>
    </aside>
    {open&&<button aria-label="Close menu" onClick={()=>setOpen(false)} className="fixed inset-0 z-40 bg-black/50 lg:hidden"/>}
    <main className="relative z-10 lg:pl-[238px]">
      <header className="sticky top-0 z-30 flex h-[74px] items-center border-b border-white/10 bg-[#092D22]/65 px-4 backdrop-blur-xl md:px-7">
        <button className="mr-3 lg:hidden" onClick={()=>setOpen(true)}><Menu size={21}/></button>
        <p className="mr-3 text-sm font-bold md:hidden">{title}</p>
        <form onSubmit={submitSearch} className="hidden max-w-md flex-1 items-center gap-3 rounded-xl border border-white/10 bg-black/10 px-4 py-2 md:flex"><Search size={16} className="shrink-0 text-white/45"/><input value={searchTerm} onChange={event=>setSearchTerm(event.target.value)} aria-label="Search AGRIWISE" placeholder="Search crops, reports, guidance..." className="min-w-0 flex-1 bg-transparent py-1 text-sm text-white outline-none placeholder:text-white/45"/></form>
        <div className="ml-auto flex items-center gap-2 md:gap-3">
          <div className="relative"><button aria-label="Notifications" onClick={()=>setNotificationsOpen(value=>!value)} className="relative grid h-10 w-10 place-items-center rounded-full border border-white/10 bg-white/5"><Bell size={17}/>{notificationCount>0&&<span className="absolute right-1 top-1 grid h-4 min-w-4 place-items-center rounded-full bg-[#B6E34A] px-1 text-[9px] font-bold text-[#092D22]">{notificationCount}</span>}</button>{notificationsOpen&&<div className="absolute right-0 top-12 z-50 w-[min(320px,calc(100vw-2rem))] rounded-2xl border border-white/10 bg-[#092D22] p-3 shadow-2xl"><div className="flex items-center justify-between px-2 py-1"><p className="text-xs font-bold uppercase tracking-wider text-[#B6E34A]">Notifications</p>{notificationCount>0&&<button onClick={()=>api.post('/notifications/read-all').then(()=>{setNotificationCount(0);setNotificationRows(rows=>rows.map(row=>({...row,is_read:true})))}).catch(()=>{})} className="text-[10px] text-white/60">Mark all read</button>}</div><div className="mt-2 max-h-72 overflow-y-auto">{notificationRows.map(item=><button key={item.id} onClick={()=>{api.post(`/notifications/${item.id}/read`).catch(()=>{});setNotificationCount(count=>Math.max(0,count-(item.is_read?0:1)));setNotificationRows(rows=>rows.map(row=>row.id===item.id?{...row,is_read:true}:row));if(item.link)navigate(item.link);setNotificationsOpen(false)}} className={`mb-1 w-full rounded-xl px-3 py-2 text-left ${item.is_read?'bg-white/[.03]':'bg-[#B6E34A]/10'}`}><p className="text-xs font-bold">{item.title}</p><p className="mt-1 text-[11px] text-white/55">{item.message}</p></button>)}{notificationRows.length===0&&<p className="p-5 text-center text-xs text-white/45">No notifications</p>}</div></div>}</div>
          <Link to="/profile" className="flex items-center gap-2 border-l border-white/10 pl-3"><div className="grid h-9 w-9 place-items-center rounded-full border border-[#B6E34A]/30 bg-[#B6E34A]/10 font-bold text-[#CBEA70]">{(user.name||'F')[0]}</div><div className="hidden sm:block"><p className="text-xs font-bold">{user.name||'Farmer'}</p><p className="text-[10px] text-white/45">Farm Manager</p></div><ChevronDown size={14} className="hidden text-white/50 sm:block"/></Link>
        </div>
      </header>
      <div className="dashboard-content mx-auto max-w-[1500px] p-4 md:p-6">{children}</div>
    </main>
  </div>
}

function Overview() {
  const [history,setHistory]=useState<any[]>([])
  const [soilHistory,setSoilHistory]=useState<any[]>([])
  const [cropHistory,setCropHistory]=useState<any[]>([])
  const [profile,setProfile]=useState<any>(null)
  const [weather,setWeather]=useState<any>(null)
  const [today]=useState(()=>new Date())
  useEffect(()=>{
    api.get('/disease/history').then(r=>setHistory(r.data)).catch(()=>{})
    api.get('/soil/history').then(r=>setSoilHistory(r.data)).catch(()=>{})
    api.get('/crop/history').then(r=>setCropHistory(r.data)).catch(()=>{})
    api.get('/auth/profile').then(r=>setProfile(r.data)).catch(()=>{})
    api.get('/weather/advisory',{params:{location:'Belagavi'}}).then(r=>setWeather(r.data)).catch(()=>{})
  },[])
  const user=JSON.parse(localStorage.getItem('agriwise_user')||'{}')
  const name=profile?.name||user.name||'Farmer'
  const latest=history[0]
  const latestSoil=soilHistory[0]
  const healthy=history.filter(item=>item.disease?.toLower?.()==='healthy').length
  const diseaseCount=history.filter(item=>item.disease?.toLower?.()!== 'healthy').length
  const healthyPercent=history.length?Math.round((healthy/history.length)*100):0
  const monthly=Array.from({length:6},(_,index)=>{
    const date=new Date();date.setMonth(date.getMonth()-5+index)
    const month=date.toLocaleString('en',{month:'short'})
    const scans=history.filter(item=>{
      const created=new Date(item.created_at)
      return created.getMonth()===date.getMonth()&&created.getFullYear()===date.getFullYear()
    }).length
    return {month,scans}
  })
  const latestStatus=latest?.uncertain?'UNVERIFIED':latest?.disease==='Healthy'?'HEALTHY':'DISEASE ALERT'
  const statusColor=latest?.uncertain?'text-amber-300':latest?.disease==='Healthy'?'text-[#B6E34A]':'text-red-300'
  return <DashboardLayout title="Dashboard">
    <motion.div initial={{opacity:0,y:10}} animate={{opacity:1,y:0}}>
      <div className="mb-5 flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div><p className="text-xs uppercase tracking-[.18em] text-[#B6E34A]">Farm intelligence</p><h1 className="mt-2 text-2xl font-bold md:text-3xl">Welcome back, {name}</h1><p className="mt-1 text-sm text-white/55">{today.toLocaleDateString('en-IN',{weekday:'long',day:'numeric',month:'long',year:'numeric'})} · {languages.find(([code])=>code===profile?.preferred_language)?.[1]||'English'}</p></div>
        <Link to="/detect" className="flex items-center justify-center gap-2 rounded-xl bg-[#B6E34A] px-5 py-3 text-sm font-bold text-[#092D22]"><ScanLine size={17}/>New crop scan</Link>
      </div>

      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-5">{[
        ['Disease scans',history.length,ScanLine],
        ['Healthy detections',healthy,Leaf],
        ['Healthy crop %',history.length?`${healthyPercent}%`:'N/A',ShieldCheck],
        ['Disease alerts',diseaseCount,AlertTriangle],
        ['Recommendations',cropHistory.length,Tractor],
      ].map(([label,value,Icon]:any)=><motion.div key={label} whileHover={{y:-3}} className="rounded-2xl border border-white/10 bg-[#092D22]/72 p-4 backdrop-blur-xl"><div className="flex items-center justify-between"><span className="grid h-9 w-9 place-items-center rounded-full bg-[#B6E34A]/10 text-[#B6E34A]"><Icon size={17}/></span><span className="text-xl font-bold">{value}</span></div><p className="mt-3 text-xs text-white/55">{label}</p></motion.div>)}</div>

      <div className="mt-4 grid gap-4 xl:grid-cols-[1.55fr_.75fr]">
        <section className="relative min-h-[330px] overflow-hidden rounded-2xl border border-white/10 bg-[#092D22]/72 p-5 backdrop-blur-xl">
          <div className="flex items-center justify-between"><div><p className="text-xs font-bold uppercase tracking-[.15em] text-[#B6E34A]">Latest crop health</p><h2 className="mt-1 text-lg font-bold">Crop analysis</h2></div>{latest&&<span className={`rounded-full border border-current/20 px-3 py-1 text-[10px] font-bold ${statusColor}`}>{latestStatus}</span>}</div>
          {latest?<div className="mt-5 grid items-center gap-5 md:grid-cols-[180px_1fr]"><div className="relative mx-auto h-[210px] w-[180px] overflow-hidden rounded-2xl border border-white/10 bg-black/20"><img src={latest.image_url} alt="Latest crop scan" className="h-full w-full object-cover"/></div><div><p className="text-xs text-white/45">Crop</p><p className="mt-1 text-xl font-bold">{latest.crop||'Not identified'}</p><p className="mt-4 text-xs text-white/45">Predicted disease</p><p className="mt-1 text-2xl font-bold">{latest.disease}</p><div className="mt-4 h-2 overflow-hidden rounded-full bg-white/10"><div className="h-full rounded-full bg-[#B6E34A]" style={{width:`${Math.min(100,Math.max(0,latest.confidence*100))}%`}}/></div><p className="mt-2 text-xs text-white/60">Actual confidence: {(latest.confidence*100).toFixed(1)}% · {new Date(latest.created_at).toLocaleDateString()}</p><Link to="/detect" className="mt-5 inline-flex items-center gap-2 rounded-xl border border-[#B6E34A]/30 px-4 py-2.5 text-xs font-bold text-[#CBEA70]">View detection <ArrowIcon/></Link></div></div>:<div className="grid h-[260px] place-items-center text-center"><div><Leaf className="mx-auto text-[#B6E34A]/60" size={42}/><p className="mt-3 font-bold">No crop scan yet</p><p className="mt-1 text-sm text-white/45">Upload a leaf image to get a real model result.</p><Link to="/detect" className="mt-5 inline-block rounded-xl bg-[#B6E34A] px-5 py-3 text-sm font-bold text-[#092D22]">Start detection</Link></div></div>}
        </section>

        <section className="rounded-2xl border border-white/10 bg-[#092D22]/72 p-5 backdrop-blur-xl">
          <div className="flex items-center justify-between"><div><p className="text-xs font-bold uppercase tracking-[.15em] text-[#B6E34A]">Weather</p><h2 className="mt-1 text-lg font-bold">Field advisory</h2></div><CloudSun size={22} className="text-[#B6E34A]"/></div>
          <div className="mt-5 rounded-2xl border border-white/10 bg-black/10 p-4"><p className="text-[10px] uppercase tracking-wider text-[#B6E34A]">{weather?.source==='open_meteo'?'Live weather · Open-Meteo':weather?.source==='sample_data'?'Sample data':'Weather unavailable'}</p><p className="mt-2 text-3xl font-bold">{weather?`${weather.temperature}°C`:'--'}</p><p className="mt-1 text-xs text-white/55">{weather?`Humidity ${weather.humidity}% · Rainfall ${weather.rainfall} mm`:'Live weather could not be loaded. Open Weather Advisory to retry.'}</p></div>
          <div className="mt-3 grid grid-cols-3 gap-2">{[
            {label:'Temperature',icon:<Thermometer size={14}/>,value:weather?`${weather.temperature}°C`:'--'},
            {label:'Humidity',icon:<Droplets size={14}/>,value:weather?`${weather.humidity}%`:'--'},
            {label:'Rainfall',icon:<Wind size={14}/>,value:weather?`${weather.rainfall} mm`:'--'},
          ].map(({label,icon,value})=><div key={label} className="rounded-xl border border-white/10 p-3"><div className="text-[#B6E34A]">{icon}</div><p className="mt-2 text-[10px] text-white/45">{label}</p><p className="mt-1 text-xs font-bold">{value}</p></div>)}</div>
          <Link to="/weather" className="mt-4 flex items-center justify-between border-t border-white/10 pt-4 text-xs font-bold text-[#CBEA70]"><span>Open advisory</span><span>→</span></Link>
        </section>
      </div>

      <div className="mt-4 grid gap-4 lg:grid-cols-[1.25fr_.75fr]">
        <section className="rounded-2xl border border-white/10 bg-[#092D22]/72 p-5 backdrop-blur-xl"><div className="flex items-center justify-between"><div><p className="text-xs font-bold uppercase tracking-[.15em] text-[#B6E34A]">Activity</p><h2 className="mt-1 text-lg font-bold">Disease scan history</h2></div><Link to="/history" className="text-xs text-[#CBEA70]">View all</Link></div><div className="mt-5 h-52">{history.length?<ResponsiveContainer width="100%" height="100%"><LineChart data={monthly}><CartesianGrid stroke="#ffffff" strokeOpacity={.07} strokeDasharray="3 3"/><XAxis dataKey="month" stroke="#A8C2B2" fontSize={11}/><YAxis allowDecimals={false} stroke="#A8C2B2" fontSize={11}/><Tooltip contentStyle={{background:'#092D22',border:'1px solid rgba(255,255,255,.12)',borderRadius:'12px'}}/><Line type="monotone" dataKey="scans" stroke="#B6E34A" strokeWidth={3} dot={{fill:'#B6E34A',r:3}}/></LineChart></ResponsiveContainer>:<div className="grid h-full place-items-center text-sm text-white/45">No scan activity to chart</div>}</div></section>
        <section className="rounded-2xl border border-white/10 bg-[#092D22]/72 p-5 backdrop-blur-xl"><p className="text-xs font-bold uppercase tracking-[.15em] text-[#B6E34A]">Soil condition</p><h2 className="mt-1 text-lg font-bold">Latest soil test</h2>{latestSoil?<div className="mt-5"><div className="flex items-center justify-between"><div><p className="text-xs text-white/45">pH</p><p className="mt-1 text-2xl font-bold">{latestSoil.ph}</p></div><div className="h-16 w-16 rounded-full border-[7px] border-[#B6E34A] border-r-white/10 grid place-items-center text-sm">{Math.round(latestSoil.ph*10)}</div></div><div className="mt-5 grid grid-cols-3 gap-2">{[['N',latestSoil.nitrogen],['P',latestSoil.phosphorus],['K',latestSoil.potassium]].map(([label,value])=><div key={label} className="rounded-xl border border-white/10 p-3"><p className="text-xs text-[#B6E34A]">{label}</p><p className="mt-1 font-bold">{value}</p></div>)}</div></div>:<div className="mt-6 rounded-xl border border-dashed border-white/10 py-10 text-center text-sm text-white/45">No soil analysis yet</div>}<Link to="/soil" className="mt-4 flex items-center justify-between border-t border-white/10 pt-4 text-xs font-bold text-[#CBEA70]"><span>Analyze soil</span><span>→</span></Link></section>
      </div>

      <div className="mt-4 grid gap-4 lg:grid-cols-2">
        <section className="rounded-2xl border border-white/10 bg-[#092D22]/72 p-5 backdrop-blur-xl"><div className="flex items-center gap-3"><span className="grid h-11 w-11 place-items-center rounded-xl bg-[#B6E34A]/10 text-[#B6E34A]"><MessageSquareText size={20}/></span><div><p className="text-xs uppercase tracking-wider text-[#B6E34A]">AI farming assistant</p><h2 className="mt-1 font-bold">Ask AGRIWISE AI</h2></div></div><p className="mt-4 max-w-lg text-sm leading-6 text-white/55">Get crop, soil, irrigation and seasonal farming guidance in your preferred language.</p><Link to="/assistant" className="mt-5 inline-flex rounded-xl border border-[#B6E34A]/30 px-4 py-2.5 text-xs font-bold text-[#CBEA70]">Ask a question</Link></section>
        <section className="rounded-2xl border border-white/10 bg-[#092D22]/72 p-5 backdrop-blur-xl"><div className="flex items-center justify-between"><div><p className="text-xs uppercase tracking-wider text-[#B6E34A]">Recent activity</p><h2 className="mt-1 font-bold">Latest farm updates</h2></div><History size={18} className="text-white/45"/></div><div className="mt-4 space-y-2">{history.slice(0,3).map(item=><Link key={item.id} to="/history" className="flex items-center justify-between rounded-xl border border-white/10 px-4 py-3"><div><p className="text-sm font-bold">{item.disease}</p><p className="mt-1 text-[10px] text-white/45">{item.crop||'Crop unknown'} · {new Date(item.created_at).toLocaleDateString()}</p></div><span className="text-xs text-[#CBEA70]">{(item.confidence*100).toFixed(0)}%</span></Link>)}{history.length===0&&<p className="rounded-xl border border-dashed border-white/10 py-8 text-center text-sm text-white/45">No recent farm activity</p>}</div></section>
      </div>
    </motion.div>
  </DashboardLayout>
}

function ArrowIcon(){return <span aria-hidden="true">→</span>}

function Detect() {
  const [file,setFile]=useState<File|null>(null); const [preview,setPreview]=useState(''); const [loading,setLoading]=useState(false); const [result,setResult]=useState<any>(null); const [error,setError]=useState('')
  const submit=async(e:FormEvent)=>{
    e.preventDefault(); if(!file)return
    setLoading(true);setError('')
    const data=new FormData();data.append('image',file)
    try {const r=await api.post('/disease/predict',data,{headers:{'Content-Type':'multipart/form-data'}});setResult(r.data)}catch(e:any){setError(e.response?.data?.detail||'Prediction failed')}finally{setLoading(false)}
  }
  return <DashboardLayout title="Disease Detection"><div className="grid gap-5 lg:grid-cols-2"><form onSubmit={submit} className="rounded-2xl border border-slate-100 bg-white p-6"><h2 className="text-xl font-bold">Upload crop leaf image</h2><p className="mt-1 text-sm text-slate-500">JPEG, PNG or WebP · Maximum 10 MB</p><label className="mt-5 grid min-h-72 place-items-center rounded-2xl border-2 border-dashed border-leaf/40 bg-cream text-center">
    {preview?<img src={preview} alt="Leaf preview" className="h-72 w-full rounded-xl object-cover"/>:<div><UploadCloud className="mx-auto text-leaf" size={38}/><p className="mt-3 font-bold">Choose or drop an image</p></div>}
    <input className="hidden" type="file" accept="image/jpeg,image/png,image/webp" onChange={e=>{const f=e.target.files?.[0];if(f){setFile(f);setPreview(URL.createObjectURL(f));setResult(null)}}}/>
  </label><button disabled={!file||loading} className="mt-5 w-full rounded-xl bg-forest py-3 font-bold text-white disabled:opacity-50">{loading?'Analyzing...':'Analyze image'}</button>{error&&<p className="mt-3 rounded-lg bg-red-50 p-3 text-sm text-red-700">{error}</p>}</form>
  <div className="rounded-2xl border border-slate-100 bg-white p-6"><h2 className="text-xl font-bold">Prediction result</h2>{!result&&<div className="mt-5 grid min-h-72 place-items-center rounded-2xl bg-slate-50 text-center"><div><ScanLine className="mx-auto text-slate-300" size={40}/><p className="mt-3 text-sm text-slate-500">Your diagnosis result will appear here</p></div></div>}
    {result&&<div className="mt-5">{result.status==='model_not_ready'?<div className="rounded-2xl border border-amber-200 bg-amber-50 p-5"><p className="font-bold text-amber-800">Model not ready</p><p className="mt-2 text-sm leading-6 text-amber-700">{result.message}</p></div>:<>{result.model_warning&&<div role="alert" className="mb-4 rounded-2xl border border-amber-300 bg-amber-50 p-4 text-sm leading-6 text-amber-900"><strong>Prototype model — not for real diagnosis.</strong> {result.model_warning}</div>}<div className="rounded-2xl bg-cream p-5"><p className="text-xs font-bold text-slate-400">DETECTED RESULT</p><p className="mt-2 text-2xl font-black text-forest">{result.disease}</p><p className="mt-1 text-sm text-slate-500">{result.crop||'Crop not identified'} · {(result.confidence*100).toFixed(1)}% confidence</p></div>{result.knowledge?.symptoms&&<div className="mt-4 space-y-3 text-sm">{[['Symptoms',result.knowledge.symptoms],['Possible causes',result.knowledge.causes],['Prevention',result.knowledge.prevention],['Management',result.knowledge.management]].map(([title,text])=><div key={title} className="rounded-xl border border-slate-100 p-4"><p className="font-bold">{title}</p><p className="mt-1 text-slate-600">{text}</p></div>)}</div>}<p className="mt-4 text-xs text-slate-400">Preliminary guidance only. Consult a local agricultural expert for serious cases.</p></>}</div>}
  </div></div></DashboardLayout>
}

function Assistant() {
  const [messages,setMessages]=useState<{role:string;content:string;provider?:string;fallback_reason?:string}[]>([{role:'assistant',content:'Hello! Ask me about crop diseases, soil, irrigation or seasonal farming.'}])
  const [text,setText]=useState('')
  const [language,setLanguage]=useState('en')
  const [busy,setBusy]=useState(false)
  const [conversationId,setConversationId]=useState<number|null>(null)
  const [error,setError]=useState('')
  const send=async(e:FormEvent)=>{
    e.preventDefault()
    if(!text.trim())return
    const content=text.trim()
    setText('');setError('')
    setMessages(m=>[...m,{role:'user',content}])
    setBusy(true)
    try{
      const r=await api.post('/assistant/chat',{message:content,language,conversation_id:conversationId})
      setConversationId(r.data.conversation_id)
      setMessages(m=>[...m,{role:'assistant',content:r.data.answer,provider:r.data.provider,fallback_reason:r.data.fallback_reason}])
    }catch(e:any){
      setError(e.response?.data?.detail||'The assistant service is unavailable. Please try again.')
    }finally{setBusy(false)}
  }
  return <DashboardLayout title="AI Farming Assistant"><div className="grid gap-5 lg:grid-cols-[250px_1fr]">
    <aside className="rounded-2xl bg-white p-5"><p className="text-xs font-bold text-slate-500">RESPONSE LANGUAGE</p><select value={language} onChange={e=>setLanguage(e.target.value)} className="mt-3 w-full rounded-xl border border-slate-200 px-3 py-3">{languages.map(([v,n])=><option key={v} value={v}>{n}</option>)}</select><p className="mt-5 rounded-xl bg-amber-50 p-3 text-xs leading-5 text-amber-800">OpenAI-compatible responses are used when configured. Otherwise the assistant explicitly uses the local knowledge fallback.</p></aside>
    <div className="flex h-[620px] flex-col rounded-2xl border border-slate-100 bg-white"><div className="border-b p-5 font-bold">Farming chat</div>
      <div className="flex-1 space-y-4 overflow-auto p-5">{messages.map((m,i)=><div key={i} className={`flex ${m.role==='user'?'justify-end':'justify-start'}`}><div className={`max-w-[85%] rounded-2xl px-4 py-3 text-sm leading-6 ${m.role==='user'?'bg-forest text-white':'bg-slate-100 text-ink'}`}>{m.content}{m.provider&&<p className="mt-2 border-t border-slate-300/50 pt-2 text-[10px] font-semibold text-slate-500">{m.provider==='openai_compatible'?'OpenAI-compatible provider':'Local knowledge fallback'}{m.fallback_reason?` · ${m.fallback_reason}`:''}</p>}</div></div>)}
      {busy&&<p className="text-xs text-slate-500">AGRIWISE AI is preparing a response…</p>}{error&&<p role="alert" className="rounded-lg bg-red-50 p-3 text-sm text-red-700">{error}</p>}</div>
      <form onSubmit={send} className="flex gap-3 border-t p-4"><input value={text} onChange={e=>setText(e.target.value)} placeholder="Ask an agriculture question..." className="flex-1 rounded-xl border border-slate-200 px-4 outline-none focus:border-leaf"/><button disabled={busy||!text.trim()} className="rounded-xl bg-forest p-3 text-white disabled:opacity-50"><Send size={19}/></button></form>
    </div>
  </div></DashboardLayout>
}

function Soil() {
  const [loading,setLoading]=useState(false); const [result,setResult]=useState<any>(null)
  const submit=async(e:FormEvent<HTMLFormElement>)=>{e.preventDefault();setLoading(true);const f=new FormData(e.currentTarget);const payload={ph:Number(f.get('ph')),nitrogen:Number(f.get('nitrogen')),phosphorus:Number(f.get('phosphorus')),potassium:Number(f.get('potassium')),soil_type:String(f.get('soil_type')),moisture:Number(f.get('moisture')),location:String(f.get('location')||''),crop:String(f.get('crop'))};try{const r=await api.post('/soil/analyze',payload);setResult(r.data)}catch{setResult({error:'Unable to analyze soil'})}finally{setLoading(false)}}
  return <DashboardLayout title="Soil Analysis"><div className="grid gap-5 lg:grid-cols-2"><form onSubmit={submit} className="rounded-2xl bg-white p-6"><h2 className="text-xl font-bold">Enter soil values</h2><p className="mt-1 text-sm text-slate-500">Values should come from a recent soil test.</p><div className="mt-5 grid gap-4 sm:grid-cols-2">{[['ph','Soil pH','0-14','6.5'],['nitrogen','Nitrogen','kg/ha','45'],['phosphorus','Phosphorus','kg/ha','35'],['potassium','Potassium','kg/ha','40'],['moisture','Moisture','%','55']].map(([name,label,unit,defaultValue])=><label key={name} className="text-sm font-semibold">{label}<input name={name} type="number" step="0.1" required defaultValue={defaultValue} className="mt-2 w-full rounded-xl border border-slate-200 px-4 py-3"/><span className="mt-1 block text-xs font-normal text-slate-400">{unit}</span></label>)}</div><div className="mt-4 grid gap-4 sm:grid-cols-2"><label className="text-sm font-semibold">Soil type<select name="soil_type" className="mt-2 w-full rounded-xl border border-slate-200 px-4 py-3"><option>Loamy</option><option>Sandy</option><option>Clay</option><option>Silty</option><option>Black</option><option>Red</option></select></label><label className="text-sm font-semibold">Selected crop<input name="crop" required defaultValue="Tomato" className="mt-2 w-full rounded-xl border border-slate-200 px-4 py-3"/></label></div><label className="mt-4 block text-sm font-semibold">Location<input name="location" placeholder="Village / district" className="mt-2 w-full rounded-xl border border-slate-200 px-4 py-3"/></label><button disabled={loading} className="mt-5 w-full rounded-xl bg-forest py-3 font-bold text-white">{loading?'Analyzing...':'Analyze soil health'}</button></form><div className="rounded-2xl bg-white p-6"><h2 className="text-xl font-bold">Soil assessment</h2>{!result&&<div className="mt-5 grid h-72 place-items-center rounded-2xl bg-slate-50 text-slate-400">Enter values to see indicators</div>}{result?.error&&<p className="mt-5 text-red-600">{result.error}</p>}{result&&!result.error&&<div className="mt-5"><div className="rounded-2xl bg-cream p-5"><p className="text-xs font-bold text-slate-400">OVERALL CONDITION</p><p className="mt-2 text-xl font-bold text-forest">{result.condition}</p></div><div className="mt-4 space-y-2">{result.indicators.map((item:string,i:number)=><div key={i} className="rounded-xl border border-slate-100 px-4 py-3 text-sm text-slate-600"><span className="mr-2 text-leaf">●</span>{item}</div>)}</div><p className="mt-5 rounded-xl bg-amber-50 p-3 text-xs leading-5 text-amber-700">{result.disclaimer}</p>{result.id&&<ReportDownloadButton path={`/reports/soil/${result.id}`} label="Download PDF report" className="mt-4 inline-flex rounded-xl border border-slate-200 px-4 py-3 text-sm font-bold"/>}</div>}</div></div></DashboardLayout>
}

function Crops() {
  const [loading,setLoading]=useState(false)
  const [result,setResult]=useState<any>(null)
  const [error,setError]=useState('')
  const submit=async(e:FormEvent<HTMLFormElement>)=>{
    e.preventDefault();setLoading(true);setError('')
    const f=new FormData(e.currentTarget)
    const payload={nitrogen:Number(f.get('nitrogen')),phosphorus:Number(f.get('phosphorus')),potassium:Number(f.get('potassium')),temperature:Number(f.get('temperature')),humidity:Number(f.get('humidity')),ph:Number(f.get('ph')),rainfall:Number(f.get('rainfall'))}
    try{const r=await api.post('/crop/recommend',payload);setResult(r.data)}
    catch(e:any){setError(e.response?.data?.detail||'Unable to generate recommendation')}
    finally{setLoading(false)}
  }
  return <DashboardLayout title="Crop Recommendation"><div className="grid gap-5 lg:grid-cols-2">
    <form onSubmit={submit} className="rounded-2xl bg-white p-6"><h2 className="text-xl font-bold">Environmental inputs</h2><div className="mt-5 grid gap-4 sm:grid-cols-2">{[['nitrogen','Nitrogen','50'],['phosphorus','Phosphorus','40'],['potassium','Potassium','40'],['temperature','Temperature (°C)','28'],['humidity','Humidity (%)','70'],['ph','Soil pH','6.5'],['rainfall','Rainfall (mm)','120']].map(([name,label,value])=><label key={name} className="text-sm font-semibold">{label}<input name={name} type="number" step="0.1" required defaultValue={value} className="mt-2 w-full rounded-xl border border-slate-200 px-4 py-3"/></label>)}</div><button disabled={loading} className="mt-5 w-full rounded-xl bg-forest py-3 font-bold text-white">{loading?'Calculating...':'Get crop recommendations'}</button></form>
    <div className="rounded-2xl bg-white p-6"><h2 className="text-xl font-bold">Recommended crops</h2>{!result&&!error&&<div className="mt-5 grid h-72 place-items-center rounded-2xl bg-slate-50 text-slate-500">Recommendations will appear here</div>}{error&&<p role="alert" className="mt-5 text-red-700">{error}</p>}
      {result&&<><p className={`mt-3 rounded-xl px-3 py-2 text-xs font-semibold ${result.model_status==='trained_random_forest'?'bg-green-50 text-green-800':'bg-amber-50 text-amber-800'}`}>{result.model_status==='trained_random_forest'?'Trained Random Forest model':'Rule-based demonstration — train and install the crop model for ML results'}</p><div className="mt-4 space-y-3">{result.recommendations.map((item:any,i:number)=><div key={item.crop} className="flex items-center justify-between rounded-2xl border border-slate-100 p-4"><div><p className="font-bold text-forest">{i+1}. {item.crop}</p><p className="mt-1 text-xs text-slate-500">{item.reason}</p></div><span className="rounded-full bg-leaf/10 px-3 py-1 text-sm font-bold text-forest">{Math.round(item.score*100)}%</span></div>)}</div><p className="mt-5 text-xs leading-5 text-slate-600">{result.disclaimer}</p></>}
    </div>
  </div></DashboardLayout>
}

function Weather() {
  const [location,setLocation]=useState('Belagavi, Karnataka, India')
  const [result,setResult]=useState<any>(null)
  const [loading,setLoading]=useState(false)
  const [error,setError]=useState('')
  const submit=async(e:FormEvent)=>{
    e.preventDefault();setLoading(true);setError('')
    try{const r=await api.get('/weather/advisory',{params:{location}});setResult(r.data)}
    catch(e:any){setResult(null);setError(e.response?.data?.detail||'Live weather is currently unavailable. Try again later.')}
    finally{setLoading(false)}
  }
  return <DashboardLayout title="Weather Advisory"><form onSubmit={submit} className="flex flex-col gap-3 rounded-2xl bg-white p-5 sm:flex-row"><input value={location} onChange={e=>setLocation(e.target.value)} className="min-w-0 flex-1 rounded-xl border border-slate-200 px-4 py-3" placeholder="Enter city or region" required minLength={2}/><button disabled={loading} className="rounded-xl bg-forest px-5 py-3 font-bold text-white disabled:opacity-60">{loading?'Loading live weather...':'Get live advisory'}</button></form>
    {error&&<p role="alert" className="mt-4 rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-800">{error}</p>}
    {result&&<div className="mt-5 grid gap-5 lg:grid-cols-3"><div className="rounded-2xl bg-white p-6"><Thermometer className="text-leaf"/><p className="mt-4 text-sm text-slate-500">Temperature</p><p className="mt-1 text-3xl font-black">{result.temperature}°C</p></div><div className="rounded-2xl bg-white p-6"><Droplets className="text-leaf"/><p className="mt-4 text-sm text-slate-500">Humidity</p><p className="mt-1 text-3xl font-black">{result.humidity}%</p></div><div className="rounded-2xl bg-white p-6"><CloudSun className="text-leaf"/><p className="mt-4 text-sm text-slate-500">Rainfall today</p><p className="mt-1 text-3xl font-black">{result.rainfall} mm</p></div><div className="rounded-2xl border border-green-200 bg-green-50 p-6 lg:col-span-3"><div className="flex flex-col justify-between gap-2 sm:flex-row sm:items-center"><p className="font-bold text-green-900">{result.condition} · {result.location}</p><span className="text-xs font-semibold text-green-800">Live data · Open-Meteo · {result.observed_at}</span></div><p className="mt-3 text-sm text-green-900">{result.advisory}</p><p className="mt-2 text-xs text-green-800">Weather can vary locally. Use field observations and official local advisories for decisions.</p></div></div>}
  </DashboardLayout>
}

function HistoryPage() {
  const [rows,setRows]=useState<any[]>([])
  const load=()=>api.get('/disease/history').then(r=>setRows(r.data)).catch(()=>setRows([]))
  useEffect(()=>{load()},[])
  const remove=async(id:number)=>{await api.delete(`/disease/${id}`);load()}
  return <DashboardLayout title="Detection History"><div className="rounded-2xl bg-white"><div className="border-b px-6 py-5"><h2 className="font-bold">Previous crop scans</h2></div>{rows.length===0?<div className="grid h-64 place-items-center text-slate-400">No detections yet</div>:<div className="divide-y">{rows.map(row=><div key={row.id} className="flex flex-col gap-4 px-6 py-5 sm:flex-row sm:items-center sm:justify-between"><div><p className="font-bold">{row.disease}</p><p className="mt-1 text-sm text-slate-500">{row.crop||'Unknown crop'} · {(row.confidence*100).toFixed(1)}% · {new Date(row.created_at).toLocaleString()}</p></div><div className="flex gap-2"><ReportDownloadButton path={`/reports/disease/${row.id}`} label="PDF" className="rounded-xl border border-slate-200 px-3 py-2 text-sm font-bold"/><button onClick={()=>remove(row.id)} className="rounded-xl bg-red-50 px-3 py-2 text-sm font-bold text-red-600">Delete</button></div></div>)}</div>}</div></DashboardLayout>
}

function Reports() {
  const [diseaseRows,setDiseaseRows]=useState<any[]>([])
  const [soilRows,setSoilRows]=useState<any[]>([])
  useEffect(()=>{
    api.get('/disease/history').then(r=>setDiseaseRows(r.data)).catch(()=>{})
    api.get('/soil/history').then(r=>setSoilRows(r.data)).catch(()=>{})
  },[])
  return <DashboardLayout title="Reports"><div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
    {diseaseRows.map(row=><div key={`disease-${row.id}`} className="rounded-2xl bg-white p-5"><span className="grid h-10 w-10 place-items-center rounded-xl bg-red-50 text-red-500"><FileText size={19}/></span><p className="mt-4 font-bold">Disease report #{row.id}</p><p className="mt-1 text-sm text-slate-500">{row.disease}</p><ReportDownloadButton path={`/reports/disease/${row.id}`} label="Download PDF" className="mt-5 inline-flex rounded-xl bg-forest px-4 py-2 text-sm font-bold text-white"/></div>)}
    {soilRows.map(row=><div key={`soil-${row.id}`} className="rounded-2xl bg-white p-5"><span className="grid h-10 w-10 place-items-center rounded-xl bg-amber-50 text-amber-600"><FlaskConical size={19}/></span><p className="mt-4 font-bold">Soil report #{row.id}</p><p className="mt-1 text-sm text-slate-500">{row.crop} · pH {row.ph}</p><ReportDownloadButton path={`/reports/soil/${row.id}`} label="Download PDF" className="mt-5 inline-flex rounded-xl bg-forest px-4 py-2 text-sm font-bold text-white"/></div>)}
  </div>{diseaseRows.length===0&&soilRows.length===0&&<div className="mt-5 rounded-2xl bg-white p-10 text-center text-slate-400">No reports available yet</div>}</DashboardLayout>
}

function Profile() {
  const [profile,setProfile]=useState<any>(null)
  const [saving,setSaving]=useState(false)
  const [message,setMessage]=useState('')
  useEffect(()=>{api.get('/auth/profile').then(r=>setProfile(r.data)).catch(()=>{})},[])
  const save=async(event:FormEvent<HTMLFormElement>)=>{
    event.preventDefault()
    const form=new FormData(event.currentTarget)
    setSaving(true);setMessage('')
    try{
      const r=await api.patch('/auth/profile',{
        name:String(form.get('name')),
        phone:String(form.get('phone')||''),
        location:String(form.get('location')||''),
        farm_size:Number(form.get('farm_size'))||null,
        primary_crop:String(form.get('primary_crop')||''),
      })
      setProfile(r.data)
      localStorage.setItem('agriwise_user',JSON.stringify({...JSON.parse(localStorage.getItem('agriwise_user')||'{}'),name:r.data.name,role:r.data.role}))
      setMessage('Profile updated successfully.')
    }catch(e:any){setMessage(e.response?.data?.detail||'Unable to update profile.')}
    finally{setSaving(false)}
  }
  return <DashboardLayout title="Profile"><div className="grid gap-5 lg:grid-cols-[300px_1fr]"><div className="rounded-2xl bg-white p-6"><div className="flex items-center gap-4"><div className="grid h-16 w-16 place-items-center rounded-full bg-leaf/15 text-2xl font-bold text-forest">{profile?.name?.[0]||'F'}</div><div><p className="text-xl font-bold">{profile?.name||'Farmer'}</p><p className="text-sm text-slate-500">{profile?.email}</p></div></div><div className="mt-6 space-y-3"><div className="rounded-xl border border-slate-100 p-4"><p className="text-xs text-slate-400">Role</p><p className="mt-1 font-bold capitalize">{profile?.role||'farmer'}</p></div><div className="rounded-xl border border-slate-100 p-4"><p className="text-xs text-slate-400">Preferred language</p><p className="mt-1 font-bold">{languages.find(([code])=>code===profile?.preferred_language)?.[1]||profile?.preferred_language||'English'}</p></div></div></div>
    <form onSubmit={save} className="rounded-2xl bg-white p-6"><h2 className="font-bold">Edit farm profile</h2>{profile&&<div className="mt-5 grid gap-4 sm:grid-cols-2"><label className="text-sm font-semibold">Full name<input name="name" required minLength={2} defaultValue={profile.name||''} className="mt-2 w-full rounded-xl border border-slate-200 px-4 py-3"/></label><label className="text-sm font-semibold">Phone number<input name="phone" defaultValue={profile.phone||''} className="mt-2 w-full rounded-xl border border-slate-200 px-4 py-3"/></label><label className="text-sm font-semibold">Location<input name="location" defaultValue={profile.profile?.location||''} className="mt-2 w-full rounded-xl border border-slate-200 px-4 py-3"/></label><label className="text-sm font-semibold">Primary crop<input name="primary_crop" defaultValue={profile.profile?.primary_crop||''} className="mt-2 w-full rounded-xl border border-slate-200 px-4 py-3"/></label><label className="text-sm font-semibold">Farm size (acres)<input name="farm_size" type="number" min="0" step="0.1" defaultValue={profile.profile?.farm_size??''} className="mt-2 w-full rounded-xl border border-slate-200 px-4 py-3"/></label></div>}<button disabled={saving||!profile} className="mt-5 rounded-xl bg-forest px-5 py-3 font-bold text-white disabled:opacity-50">{saving?'Saving...':'Save profile'}</button>{message&&<p className="mt-4 text-sm text-slate-600">{message}</p>}</form></div></DashboardLayout>
}

function Settings() {
  const [language,setLanguage]=useState('en')
  const [message,setMessage]=useState('')
  const [busy,setBusy]=useState(false)
  useEffect(()=>{api.get('/auth/profile').then(r=>setLanguage(r.data.preferred_language||'en')).catch(()=>{})},[])
  const saveLanguage=async()=>{
    setBusy(true);setMessage('')
    try{
      await api.patch('/auth/profile',{preferred_language:language})
      setMessage('Language preference saved.')
    }catch(e:any){setMessage(e.response?.data?.detail||'Unable to save language preference.')}
    finally{setBusy(false)}
  }
  const changePassword=async(event:FormEvent<HTMLFormElement>)=>{
    event.preventDefault()
    const form=new FormData(event.currentTarget)
    const currentPassword=String(form.get('current_password'))
    const newPassword=String(form.get('new_password'))
    const confirmPassword=String(form.get('confirm_password'))
    if(newPassword!==confirmPassword){setMessage('New passwords do not match.');return}
    setBusy(true);setMessage('')
    try{
      await api.post('/auth/change-password',{current_password:currentPassword,new_password:newPassword})
      event.currentTarget.reset()
      setMessage('Password changed successfully.')
      localStorage.removeItem('agriwise_token')
      localStorage.removeItem('agriwise_refresh_token')
      localStorage.removeItem('agriwise_user')
      window.setTimeout(()=>{window.location.href='/login'},600)
    }catch(e:any){setMessage(e.response?.data?.detail||'Unable to change password.')}
    finally{setBusy(false)}
  }
  return <DashboardLayout title="Settings"><div className="grid max-w-4xl gap-5 lg:grid-cols-2">
    <div className="rounded-2xl bg-white p-6"><h2 className="font-bold">Language preference</h2><select value={language} onChange={e=>setLanguage(e.target.value)} className="mt-3 w-full rounded-xl border border-slate-200 px-4 py-3">{languages.map(([v,n])=><option key={v} value={v}>{n}</option>)}</select><button disabled={busy} onClick={saveLanguage} className="mt-5 rounded-xl bg-forest px-5 py-3 font-bold text-white disabled:opacity-50">Save language</button></div>
    <form onSubmit={changePassword} className="rounded-2xl bg-white p-6"><h2 className="font-bold">Change password</h2><div className="mt-4 space-y-3"><label className="block text-sm font-semibold">Current password<input name="current_password" type="password" required className="mt-2 w-full rounded-xl border border-slate-200 px-4 py-3"/></label><label className="block text-sm font-semibold">New password<input name="new_password" type="password" required minLength={8} className="mt-2 w-full rounded-xl border border-slate-200 px-4 py-3"/></label><label className="block text-sm font-semibold">Confirm new password<input name="confirm_password" type="password" required minLength={8} className="mt-2 w-full rounded-xl border border-slate-200 px-4 py-3"/></label></div><button disabled={busy} className="mt-5 rounded-xl bg-forest px-5 py-3 font-bold text-white disabled:opacity-50">Change password</button></form>
    {message&&<p role="status" className="rounded-xl bg-slate-100 px-4 py-3 text-sm text-slate-700 lg:col-span-2">{message}</p>}
  </div></DashboardLayout>
}

function AdminDashboard() {
  const [stats,setStats]=useState<any>(null)
  const [users,setUsers]=useState<any[]>([])
  const [denied,setDenied]=useState(false)
  useEffect(()=>{
    api.get('/admin/dashboard').then(r=>setStats(r.data)).catch(()=>setDenied(true))
    api.get('/admin/users').then(r=>setUsers(r.data)).catch(()=>{})
  },[])
  return <DashboardLayout title="Admin Analytics"><div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">{[['Registered users',stats?.users||0],['Predictions',stats?.predictions||0],['Soil analyses',stats?.soil_analyses||0],['Crop recommendations',stats?.crop_recommendations||0]].map(([label,value])=><div key={label} className="rounded-2xl bg-white p-5"><p className="text-3xl font-black text-forest">{value}</p><p className="mt-2 text-sm text-slate-500">{label}</p></div>)}</div>
    {denied&&<p className="mt-5 rounded-xl bg-amber-50 p-4 text-sm text-amber-700">Administrator role required.</p>}
    {users.length>0&&<div className="mt-5 overflow-hidden rounded-2xl bg-white"><div className="border-b px-5 py-4 font-bold text-ink">Registered users</div><div className="divide-y">{users.map(user=><div key={user.id} className="grid gap-2 px-5 py-4 text-sm sm:grid-cols-[40px_1fr_1fr_120px]"><span className="text-slate-400">#{user.id}</span><span className="font-semibold text-ink">{user.name}</span><span className="text-slate-500">{user.email}</span><span className="font-semibold capitalize text-forest">{user.role}</span></div>)}</div></div>}
  </DashboardLayout>
}

export function AppRoutes() {
  return <Routes>
    <Route path="/" element={<Landing/>}/>
    <Route path="/login" element={<AuthPage/>}/>
    <Route path="/register" element={<AuthPage register/>}/>
    <Route path="/forgot-password" element={<ForgotPassword/>}/>
    <Route path="/dashboard" element={<Protected><Overview/></Protected>}/>
    <Route path="/detect" element={<Protected><Detect/></Protected>}/>
    <Route path="/assistant" element={<Protected><Assistant/></Protected>}/>
    <Route path="/soil" element={<Protected><Soil/></Protected>}/>
    <Route path="/crops" element={<Protected><Crops/></Protected>}/>
    <Route path="/weather" element={<Protected><Weather/></Protected>}/>
    <Route path="/history" element={<Protected><HistoryPage/></Protected>}/>
    <Route path="/reports" element={<Protected><Reports/></Protected>}/>
    <Route path="/profile" element={<Protected><Profile/></Protected>}/>
    <Route path="/settings" element={<Protected><Settings/></Protected>}/>
    <Route path="/admin" element={<Protected><AdminDashboard/></Protected>}/>
    <Route path="*" element={<Navigate to="/" replace/>}/>
  </Routes>
}

export default function App() {
  return <BrowserRouter><AppRoutes /></BrowserRouter>
}
