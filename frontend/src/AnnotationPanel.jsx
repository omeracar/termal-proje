import { useEffect, useRef, useState } from 'react'
import axios from 'axios'

const API = 'http://localhost:8000/api/v1'

export default function AnnotationPanel({ file }) {
  const canvasRef = useRef(null)
  const imageRef = useRef(null)
  const dragRef = useRef(null)
  const [boxes, setBoxes] = useState([])
  const [selected, setSelected] = useState(-1)
  const [saving, setSaving] = useState(false)
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')
  const [datasetStatus, setDatasetStatus] = useState(null)
  const [groupId, setGroupId] = useState('')

  const loadDatasetStatus = async () => {
    try {
      const response = await axios.get(`${API}/annotations/status`)
      setDatasetStatus(response.data)
    } catch {
      setDatasetStatus(null)
    }
  }

  useEffect(() => { loadDatasetStatus() }, [])

  useEffect(() => {
    setBoxes([])
    setSelected(-1)
    setMessage('')
    setError('')
    imageRef.current = null
    if (!file) return undefined

    let cancelled = false
    let previewUrl = null
    const formData = new FormData()
    formData.append('file', file)
    axios.post(`${API}/annotations/preview`, formData, {
      responseType: 'blob',
      headers: { 'Content-Type': 'multipart/form-data' },
      timeout: 60000,
    }).then((response) => {
      if (cancelled) return
      previewUrl = URL.createObjectURL(response.data)
      const image = new Image()
      image.onload = () => {
        if (cancelled) return
        imageRef.current = image
        const canvas = canvasRef.current
        canvas.width = image.naturalWidth
        canvas.height = image.naturalHeight
        draw()
      }
      image.onerror = () => setError('Görüntü önizlemesi açılamadı')
      image.src = previewUrl
    }).catch((err) => {
      if (!cancelled) setError(err.response?.data?.detail || 'Görüntü önizlemesi hazırlanamadı')
    })

    return () => {
      cancelled = true
      if (previewUrl) URL.revokeObjectURL(previewUrl)
    }
  }, [file])

  const draw = () => {
    const canvas = canvasRef.current
    const image = imageRef.current
    if (!canvas || !image) return
    const ctx = canvas.getContext('2d')
    ctx.clearRect(0, 0, canvas.width, canvas.height)
    ctx.drawImage(image, 0, 0)
    boxes.forEach((box, index) => {
      ctx.strokeStyle = index === selected ? '#facc15' : '#22c55e'
      ctx.lineWidth = Math.max(2, canvas.width / 400)
      ctx.strokeRect(box.x, box.y, box.w, box.h)
      ctx.fillStyle = index === selected ? '#facc15' : '#22c55e'
      ctx.font = `${Math.max(14, canvas.width / 45)}px sans-serif`
      ctx.fillText(`Person ${index + 1}`, box.x + 3, Math.max(16, box.y - 5))
      if (index === selected) {
        const handle = Math.max(8, canvas.width / 100)
        ctx.fillRect(box.x + box.w - handle / 2, box.y + box.h - handle / 2, handle, handle)
      }
    })
    if (dragRef.current?.current) {
      const d = dragRef.current
      let preview
      if (d.mode === 'draw') {
        preview = { x: Math.min(d.x, d.current.x), y: Math.min(d.y, d.current.y),
          w: Math.abs(d.current.x - d.x), h: Math.abs(d.current.y - d.y) }
      } else {
        const dx = d.current.x - d.start.x
        const dy = d.current.y - d.start.y
        preview = d.mode === 'move'
          ? { ...d.original, x: Math.max(0, Math.min(canvas.width - d.original.w, d.original.x + dx)), y: Math.max(0, Math.min(canvas.height - d.original.h, d.original.y + dy)) }
          : { ...d.original, w: Math.max(4, Math.min(canvas.width - d.original.x, d.original.w + dx)), h: Math.max(4, Math.min(canvas.height - d.original.y, d.original.h + dy)) }
      }
      ctx.strokeStyle = '#38bdf8'
      ctx.lineWidth = Math.max(2, canvas.width / 400)
      ctx.setLineDash([8, 5])
      ctx.strokeRect(preview.x, preview.y, preview.w, preview.h)
      ctx.setLineDash([])
    }
  }

  useEffect(() => { draw() }, [boxes, selected])

  const point = (event) => {
    const canvas = canvasRef.current
    const rect = canvas.getBoundingClientRect()
    return {
      x: Math.max(0, Math.min(canvas.width, (event.clientX - rect.left) * canvas.width / rect.width)),
      y: Math.max(0, Math.min(canvas.height, (event.clientY - rect.top) * canvas.height / rect.height)),
    }
  }

  const onPointerDown = (event) => {
    if (!imageRef.current) return
    const p = point(event)
    const hit = boxes.findIndex((b) => p.x >= b.x && p.x <= b.x + b.w && p.y >= b.y && p.y <= b.y + b.h)
    if (hit >= 0) {
      const box = boxes[hit]
      const handle = Math.max(10, canvasRef.current.width / 80)
      const resize = p.x >= box.x + box.w - handle && p.y >= box.y + box.h - handle
      setSelected(hit)
      dragRef.current = { mode: resize ? 'resize' : 'move', index: hit, start: p, current: p, original: { ...box } }
      event.currentTarget.setPointerCapture(event.pointerId)
      return
    }
    setSelected(-1)
    dragRef.current = { mode: 'draw', x: p.x, y: p.y, current: p }
    event.currentTarget.setPointerCapture(event.pointerId)
    draw()
  }

  const onPointerMove = (event) => {
    if (!dragRef.current) return
    dragRef.current.current = point(event)
    draw()
  }

  const onPointerUp = () => {
    if (!dragRef.current) return
    const d = dragRef.current
    dragRef.current = null
    if (d.mode === 'draw') {
      const x = Math.min(d.x, d.current.x)
      const y = Math.min(d.y, d.current.y)
      const w = Math.abs(d.current.x - d.x)
      const h = Math.abs(d.current.y - d.y)
      if (w >= 4 && h >= 4) setBoxes((old) => [...old, { x, y, w, h }])
      return
    }
    const dx = d.current.x - d.start.x
    const dy = d.current.y - d.start.y
    const canvas = canvasRef.current
    setBoxes((old) => old.map((box, index) => {
      if (index !== d.index) return box
      if (d.mode === 'move') return { ...d.original,
        x: Math.max(0, Math.min(canvas.width - d.original.w, d.original.x + dx)),
        y: Math.max(0, Math.min(canvas.height - d.original.h, d.original.y + dy)) }
      return { ...d.original,
        w: Math.max(4, Math.min(canvas.width - d.original.x, d.original.w + dx)),
        h: Math.max(4, Math.min(canvas.height - d.original.y, d.original.h + dy)) }
    }))
  }

  const removeSelected = () => {
    if (selected < 0) return
    setBoxes((old) => old.filter((_, index) => index !== selected))
    setSelected(-1)
  }

  useEffect(() => {
    const onKey = (event) => {
      if (event.key === 'Delete' || event.key === 'Backspace') removeSelected()
      if (event.key === 'Escape') setSelected(-1)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [selected])

  const save = async () => {
    if (!file) return
    setSaving(true)
    setError('')
    setMessage('')
    const data = new FormData()
    data.append('file', file)
    data.append('boxes', JSON.stringify(boxes))
    data.append('reviewed', 'true')
    data.append('group_id', groupId.trim())
    try {
      const response = await axios.post(`${API}/annotations`, data, {
        headers: { 'Content-Type': 'multipart/form-data' },
        timeout: 60000,
      })
      setMessage(`Kaydedildi: ${response.data.person_boxes} kişi kutusu. Örnek ID: ${response.data.id}`)
      await loadDatasetStatus()
    } catch (err) {
      setError(err.response?.data?.detail || 'Etiket kaydedilemedi')
    } finally {
      setSaving(false)
    }
  }

  if (!file) return <p>Önce bir termal görüntü seçin.</p>

  return (
    <section className="annotation-panel">
      <h3>Manuel kişi etiketleme</h3>
      <p>Her kişinin çevresine sürükleyerek kutu çizin. Kutuyu sürükleyerek taşıyın; sağ alt köşesindeki tutamacı sürükleyerek boyutunu değiştirin. Delete ile silin. İnsan olmayan görüntüyü boş kutuyla kaydedebilirsiniz.</p>
      <label className="annotation-group">Kayıt / sahne grubu (opsiyonel)
        <input value={groupId} onChange={(event) => setGroupId(event.target.value)} placeholder="örn. claudio-session-01" maxLength={64} />
      </label>
      <small>Aynı video veya kayıttan aldığınız karelerde aynı grup kimliğini kullanın. Eğitim ve doğrulama verisi bu gruplara göre ayrılır.</small>
      <canvas ref={canvasRef} className="annotation-canvas"
        onPointerDown={onPointerDown} onPointerMove={onPointerMove}
        onPointerUp={onPointerUp} onPointerCancel={onPointerUp} />
      {datasetStatus && <p className="dataset-status">Eğitim havuzu: {datasetStatus.image_count} görüntü / {datasetStatus.label_count} etiket / {datasetStatus.group_count} kaynak grubu</p>}
      <div className="annotation-toolbar">
        <span>{boxes.length} kişi kutusu</span>
        <button type="button" className="refresh-btn" onClick={removeSelected} disabled={selected < 0}>Seçili kutuyu sil</button>
        <button type="button" className="refresh-btn" onClick={() => { setBoxes([]); setSelected(-1) }}>Tümünü temizle</button>
        <button type="button" className="upload-btn" onClick={save} disabled={saving}>{saving ? 'Kaydediliyor…' : 'Etiketleri kaydet'}</button>
      </div>
      {message && <p className="annotation-success">{message}</p>}
      {error && <p className="error">{error}</p>}
      <small>Kaydedilen kutular YOLO formatında (class 0 = person) eğitim kümesine eklenir. Bu işlem modeli anında eğitmez.</small>
    </section>
  )
}
