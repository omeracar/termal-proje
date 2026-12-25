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
    })
    if (dragRef.current?.current) {
      const d = dragRef.current
      ctx.strokeStyle = '#38bdf8'
      ctx.lineWidth = Math.max(2, canvas.width / 400)
      ctx.setLineDash([8, 5])
      ctx.strokeRect(d.x, d.y, d.current.x - d.x, d.current.y - d.y)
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
      setSelected(hit)
      return
    }
    setSelected(-1)
    dragRef.current = { x: p.x, y: p.y, current: p }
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
    const x = Math.min(d.x, d.current.x)
    const y = Math.min(d.y, d.current.y)
    const w = Math.abs(d.current.x - d.x)
    const h = Math.abs(d.current.y - d.y)
    dragRef.current = null
    if (w >= 4 && h >= 4) setBoxes((old) => [...old, { x, y, w, h }])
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
      <p>Her kişinin çevresine sürükleyerek kutu çizin. Kutuyu seçmek için içine tıklayın; Delete ile silin. İnsan olmayan görüntüyü boş kutuyla kaydedebilirsiniz.</p>
      <canvas ref={canvasRef} className="annotation-canvas"
        onPointerDown={onPointerDown} onPointerMove={onPointerMove}
        onPointerUp={onPointerUp} onPointerCancel={onPointerUp} />
      {datasetStatus && <p className="dataset-status">Eğitim havuzu: {datasetStatus.image_count} görüntü / {datasetStatus.label_count} etiket dosyası</p>}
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
