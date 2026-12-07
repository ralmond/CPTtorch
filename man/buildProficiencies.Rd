\name{buildProficiencies}
\alias{buildProficiencies}
\title{Build the Proficiency Model from Factors}
\description{
  Takes a list of factors and multiplies them together to make the proficiency
  model.
}
\usage{
buildProficiencies(factors, tred = TRED)
}
\arguments{
  \item{factors}{A list of \code{\linkS4class{CPTModel}}s which make up
    the proficiency.}
  \item{tred}{A \code{\link{tred}} object which is a redis instance.
    Defaults to the global variable \code{TRED}.}
}
\details{

  As a side effect, sets Redis field \dQuote{CPT.prof} to the product
  of the factors.

}
\value{

  A tensor giving the product of the factors.

}
\author{Russell Almond}
\seealso{
  \code{\link{tred}}, \code{\link{MstepProf}}
}
\examples{
library(ACED)
data(MiniACED)
canonicalOrder <- MiniACED.omega$Node
profStates <- c("H","M","L")
profFactors <- lapply(1:nrow(MiniACED.omega),\(prof) {
  child <- MiniACED.omega$Node[prof]
  parents <- canonicalOrder[sapply(MiniACED.omega[prof,canonicalOrder],
                                  isTRUE)]
  tvals <- rep(list(profStates),length(parents))
  if (length(tvals) > 0L) {
    names(tvals) <- parents
    cpt <- CPT_Model$new("CompensatoryGR","Normal",tvals,profStates)
  } else {
    cpt <- CPT_Model$new("Center","Normal",tvals,profStates)
  }
  cpt$child <- child
  if (length(parents) > 0L) {
    cpt$aMat <- torch_ones(1,1,device=CPTtorch_device())
  }
  cpt$bMat <- torch_tensor(matrix(FullACED.omega$Intercept[prof],1,1),
                           device=CPTtorch_device())
  cpt$linkScale <- torch_tensor(sqrt(1-FullACED.omega$R2[prof]^2),
                                device=CPTtorch_device())
  cpt$setProfOrder(canonicalOrder)
  cpt
})
names(profFactors) <- canonicalOrder
FACTORS <- profFactors
\dontrun{
TRED <- tred$new()
prof <- buildProficiencies(profFactors,TRED)
}
}
\keyword{ math }
\concept{ cpt }
\concept{ tensor }

