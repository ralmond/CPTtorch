\name{tred-class}
\docType{class}
\alias{tred-class}
\alias{tred}

\title{Class \code{"tred"}}
\description{

  This is a wrapper around a Redis instance which both handles storing
  and retrieving tensors, and isolates the Redis dependencies to a single place.


}
\section{Objects from the Class}{A virtual Class: No objects may be created from it.}
\section{Slots}{
  \describe{
    \item{\code{red}:}{A handle for the Redis instance, see \code{\link[redux]{hiredis}}.}
    \item{\code{device}:}{Should retreived tensors be generated on cpu or gpu.}
  }
}
\section{Extends}{
Class \code{R6class}, directly.
}
\section{Methods}{

  The methods with names ending in "t" work with tensors (serializing them before
  storage), while those with names ending in "s" work with numeric values (scalars).

  \describe{
    \item{\code{$GETt}}{\code{(\var{name})}.  Retrieves the tensor stored at
      \var{name}.}
    \item{\code{$GETs}}{\code{(\var{name})}.  Retrieves the numeric value stored
      at \var{name}.}
    \item{\code{$POPt}}{\code{(\var{name})}.  Pops a tensor
      from the list at \var{name}.}
    \item{\code{$POPs}}{\code{(\var{name},\var{val})}.  Pops a numeric value
      from the list at \var{name}.}
    \item{\code{$PUSHt}}{\code{(\var{name},\var{tab})}.  Pushes the tensor \var{tab}
      onto the list at \var{name}.}
    \item{\code{$PUSHs}}{\code{(\var{name},\var{val})}.  Pushes the value \var{val}
      onto the list at \var{name}.}
    \item{\code{$PLUSt}}{\code{(\var{name},\var{tab})}.  Adds the tensor \var{tab}
      onto the sum at \var{name}.}
    \item{\code{$PLUSs}}{\code{(\var{name},\var{val})}.  Adds the value \var{val}
      onto the sum at \var{name}.}
    \item{\code{$SETt}}{\code{(\var{name},\var{tensor})}.  Sets the value of
      \var{name} to \var{tensor}.}
    \item{\code{$SETs}}{\code{(\var{name},\var{val})}.  Sets the value of
      \var{name} to numeric \var{val}.}
    \item{\code{$SETCHUNKS}}{\code{(\var{cpt})}.  Sets tensors corresponding to
      the chunks of \var{cpt}.}
  }


}
\author{Russell Almond}
\seealso{
  \code{\link[redux]{hiredis}}, \code{\link[torch]{torch_serialize}}
}
\examples{
showClass("tred")
}
\keyword{classes}
