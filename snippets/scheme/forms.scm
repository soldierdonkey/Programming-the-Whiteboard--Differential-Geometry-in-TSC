;;;; Vectors, covectors and the metric of snippets/tsc_main/src/main.tsc (its sections 2
;;;; and 5), in Scheme.
;;;
;;; Same names, same order, same shapes as the TSC program, for the
;;; comparison in the article's section 5. The last block uses scmutils'
;;; up and down tuples, so run with mechanics (scmutils on MIT Scheme):
;;;
;;;   mechanics --quiet --load forms.scm --eval '(exit)'

;;; 2 points, vectors and covectors

(define-record-type tangent
  (make-tangent along-x along-y)
  tangent?
  (along-x tangent-along-x)
  (along-y tangent-along-y))

(define-record-type covector
  (make-covector dx dy)
  covector?
  (dx covector-dx)
  (dy covector-dy))

(define (apply-form form v)
  (+ (* (covector-dx form) (tangent-along-x v))
     (* (covector-dy form) (tangent-along-y v))))

;;; 5 the metric

(define-record-type metric
  (make-metric xx xy yy)
  metric?
  (xx metric-xx)
  (xy metric-xy)
  (yy metric-yy))

(define (determinant g)
  (- (* (metric-xx g) (metric-yy g)) (square (metric-xy g))))

(define (flat g v)
  (make-covector
   (+ (* (metric-xx g) (tangent-along-x v)) (* (metric-xy g) (tangent-along-y v)))
   (+ (* (metric-xy g) (tangent-along-x v)) (* (metric-yy g) (tangent-along-y v)))))

(define (sharp g form)
  (let ((det (determinant g)))
    (make-tangent
     (/ (- (* (metric-yy g) (covector-dx form)) (* (metric-xy g) (covector-dy form))) det)
     (/ (- (* (metric-xx g) (covector-dy form)) (* (metric-xy g) (covector-dx form))) det))))

;;; the demonstration
;;; df at the point (1, 0) of M, from the TSC program's output, and the
;;; metric it gives.

(define f-x 0.8096043572548461)
(define f-y 0.8690232198263131)
(define slope (make-covector f-x f-y))
(define g (make-metric (+ 1 (square f-x)) (* f-x f-y) (+ 1 (square f-y))))
(define up (sharp g slope))
(define east (make-tangent 1. 0.))

(define (show label value)
  (display label) (display value) (newline))

(define (show-error label thunk)
  (display label)
  (call-with-current-continuation
   (lambda (k)
     (with-exception-handler
      (lambda (e) (k (display (condition/report-string e))))
      thunk)))
  (newline))

(show "df(grad f) = " (apply-form slope up))
    ; df(grad f) = .5851759423688787, as in the TSC program

;; The mistake: pair two vectors, as if one were a covector. The definition
;; loads without complaint ...
(define (slope-along v w) (apply-form v w))

;; ... and the error comes only when the code runs:
(show-error "(slope-along up east): "
            (lambda () (slope-along up east)))
    ; The object #[tangent 1], passed as an argument to
    ; #[compound-procedure 2 covector-dy], is not the correct type.

;;; The same mistake with bare pairs, the way most Scheme code holds small
;;; vectors. Nothing tells a vector from a covector, so nothing fails: the
;;; result is a number that means nothing.

(define (pair-apply-form form v)
  (+ (* (car form) (car v)) (* (cdr form) (cdr v))))

(define pair-up (cons (tangent-along-x up) (tangent-along-y up)))
(define pair-east (cons 1. 0.))

(show "pair version, (pair-apply-form pair-up pair-east) = "
      (pair-apply-form pair-up pair-east))
    ; .33584336455229113, no error

;;; The same mistake with scmutils' up and down tuples, the way Sussman and
;;; Wisdom write vectors and covectors. This block needs scmutils, so run
;;; the file with mechanics. (up already names a vector above, so the tuples
;;; are made with vector->up.)

(define tuple-slope (down f-x f-y))
(define tuple-up (vector->up (vector (tangent-along-x up) (tangent-along-y up))))
(define tuple-east (vector->up (vector 1. 0.)))

;; The right pairing, a down tuple times an up tuple, is a number:
(show "tuple version, (* tuple-slope tuple-east) = "
      (* tuple-slope tuple-east))
    ; .8096043572548461, df(d/dx) = f_x, as it should be

;; The mistake: two up tuples multiply without complaint, into an outer
;; product, not a number ...
(define (tuple-slope-along v w) (* v w))
(show "(tuple-slope-along tuple-up tuple-east) = "
      (tuple-slope-along tuple-up tuple-east))
    ; #(#(.33584336455229113 .360491738224013) #(0. 0.)), no error

;; ... and the error comes only later, where the result is used as a number:
(show-error "(+ 1. (tuple-slope-along tuple-up tuple-east)): "
            (lambda () (+ 1. (tuple-slope-along tuple-up tuple-east))))
    ; Generic operator inapplicable: #[compiled-closure 3
    ; (lambda "ghelper" #x3) ...] + (1. #(#(.33584336455229113 ...) ...))
